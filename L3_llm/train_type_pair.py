"""L3 类型判定（pair 版）：用 (条款, 类型定义) 交叉编码器给 49 类打分。

与 train_type_clf.py 的区别：不学 50 路输出，而是把「这一条款是否属于该类型」
做成二分类，类型侧输入 taxonomy 的定义文本，因此 1~2 条样本的类型也能靠定义语义判别。

训练数据（每折内构造，不使用被留出合同）：
  - 风险条款 × 金标类型 → 正例
  - 风险条款 × 4 个干扰类型（优先同大类，其次随机）→ 负例
  - 无风险条款 × 1 个随机类型 → 负例（教模型「都不适用」）

评测：对每条条款给 49 个类型定义打分排序，口径与 type_ranker / train_type_clf 一致。

用法：
  python L3_llm/train_type_pair.py
  python L3_llm/train_type_pair.py --folds 1 --skip-final   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BASE_DIR = ROOT / "chinese-roberta-local"
DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
OUT_DIR = HERE / "outputs" / "type_pair_lora"
REPORT = HERE / "outputs" / "type_pair_report.json"
NONE = "NONE"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_types() -> tuple[list[dict], dict[str, str]]:
    """返回 49 类元数据与 id -> 定义文本。"""
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    items: list[dict] = []
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            items.append({
                "id": rt["id"],
                "name": rt["name"],
                "category": cat["id"],
                "doc": f"{rt['id']} {rt['name']}；所属大类：{cat['name']}；判定标准：{rt.get('criteria', '')}",
            })
    items.sort(key=lambda x: x["id"])
    return items, {t["id"]: t["doc"] for t in items}


def load_split(split: str) -> list[dict]:
    return [{**row, "split": split} for row in read_jsonl(DATA_DIR / f"{split}.jsonl")]


def type_of(row: dict) -> str:
    if int(row["label"]) != 1:
        return NONE
    return row.get("risk_type") or NONE


def build_pairs(rows: list[dict], types: list[dict], rng: random.Random, neg_per_risk: int) -> list[dict]:
    by_cat: dict[str, list[str]] = {}
    for t in types:
        by_cat.setdefault(t["category"], []).append(t["id"])
    pairs: list[dict] = []
    for row in rows:
        gold = type_of(row)
        ids = [t["id"] for t in types]
        if gold == NONE:
            pairs.append({"clause": row["text"], "type": rng.choice(ids), "label": 0})
            continue
        pairs.append({"clause": row["text"], "type": gold, "label": 1})
        same = [i for i in by_cat.get(next(t["category"] for t in types if t["id"] == gold), []) if i != gold]
        other = [i for i in ids if i != gold and i not in same]
        rng.shuffle(same)
        rng.shuffle(other)
        picked = (same + other)[:neg_per_risk]
        pairs.extend({"clause": row["text"], "type": i, "label": 0} for i in picked)
    return pairs


class PairDataset(Dataset):
    def __init__(self, pairs: list[dict], type_doc: dict[str, str], tokenizer, max_len: int):
        self.pairs = pairs
        self.type_doc = type_doc
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        p = self.pairs[idx]
        enc = self.tokenizer(
            p["clause"], self.type_doc[p["type"]], truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "token_type_ids": enc["token_type_ids"].squeeze(0),
            "labels": torch.tensor(float(p["label"]), dtype=torch.float),
        }


def build_model():
    model = AutoModelForSequenceClassification.from_pretrained(BASE_DIR, num_labels=1)
    lora = LoraConfig(
        task_type="SEQ_CLS", r=8, lora_alpha=32, lora_dropout=0.1,
        target_modules=["query", "value"], modules_to_save=["classifier"],
    )
    return get_peft_model(model, lora)


def fit(pairs: list[dict], type_doc: dict, tokenizer, args, device) -> object:
    set_seed(args.seed)
    model = build_model().to(device)
    loader = DataLoader(
        PairDataset(pairs, type_doc, tokenizer, args.max_len),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total = max(1, len(loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * 0.1), total)
    pos = sum(p["label"] for p in pairs) or 1
    pos_weight = torch.tensor([(len(pairs) - pos) / pos], device=device)
    loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
            ).logits.squeeze(-1)
            loss = loss_fct(logits.float(), batch["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss)
        print(f"    epoch {epoch}: loss {running / max(1, len(loader)):.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def score_rows(model, rows: list[dict], types: list[dict], type_doc: dict, tokenizer, args, device) -> np.ndarray:
    """每条条款对 49 个类型定义打分，返回 (n_rows, 49) 的 sigmoid 概率。"""
    model.eval()
    out = np.zeros((len(rows), len(types)), dtype=np.float32)
    for ti, t in enumerate(types):
        pairs = [{"clause": r["text"], "type": t["id"], "label": 0} for r in rows]
        loader = DataLoader(
            PairDataset(pairs, type_doc, tokenizer, args.max_len),
            batch_size=args.batch_size * 2, shuffle=False, num_workers=0,
        )
        scores = []
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
            ).logits.squeeze(-1)
            scores.append(torch.sigmoid(logits.float()).cpu().numpy())
        out[:, ti] = np.concatenate(scores) if scores else 0.0
    return out


def evaluate(scores: np.ndarray, rows: list[dict], types: list[dict], cands: list[list[str]] | None,
             threshold: float = 0.5) -> dict:
    ids = [t["id"] for t in types]
    ks = (1, 3, 5, 8)
    hits = {k: 0 for k in ks}
    union_hits = 0
    union_sizes = []
    n_risk = top1 = binary_ok = 0
    for i, row in enumerate(rows):
        order = np.argsort(-scores[i])
        ranked = [ids[j] for j in order]
        pred = ranked[0] if scores[i][order[0]] >= threshold else NONE
        binary_ok += int((pred != NONE) == (int(row["label"]) == 1))
        gold = type_of(row)
        if gold == NONE:
            continue
        n_risk += 1
        top1 += int(ranked[0] == gold)
        for k in ks:
            hits[k] += int(gold in ranked[:k])
        if cands:
            merged = list(dict.fromkeys(ranked[:8] + cands[i]))
            union_sizes.append(len(merged))
            union_hits += int(gold in merged)
    n = len(rows)
    return {
        "n": n, "n_risk": n_risk,
        "binary_acc": round(binary_ok / n, 4) if n else None,
        "risk_top1": round(top1 / n_risk, 4) if n_risk else None,
        **{f"recall@{k}": round(hits[k] / n_risk, 4) if n_risk else None for k in ks},
        "union@8": round(union_hits / n_risk, 4) if n_risk and union_sizes else None,
        "union_size": round(sum(union_sizes) / len(union_sizes), 2) if union_sizes else None,
    }


def ranker_metrics(ranker, rows: list[dict], cands: list[list[str]]) -> dict:
    ok = {k: 0 for k in (1, 3, 5, 8)}
    n_risk = 0
    for row, c in zip(rows, cands):
        gold = type_of(row)
        if gold == NONE:
            continue
        n_risk += 1
        for k in ok:
            ok[k] += int(gold in c[:k])
    return {"n_risk": n_risk, **{f"recall@{k}": round(ok[k] / n_risk, 4) if n_risk else None for k in ok}}


def main() -> None:
    parser = argparse.ArgumentParser(description="条款-类型定义 交叉编码器")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--neg-per-risk", type=int, default=4)
    parser.add_argument("--folds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument("--skip-final", action="store_true")
    args = parser.parse_args()

    from type_ranker import TypeRanker

    types, type_doc = load_types()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_rows = load_split("train")
    real = [r for r in train_rows if r.get("origin") in (None, "llm_annotated")]
    synthetic = [r for r in train_rows if r.get("origin") not in (None, "llm_annotated")]
    docs = sorted({r["doc_id"] for r in real})[: args.folds or None]
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    ranker = TypeRanker(device=str(device))
    print(f"types={len(types)} train={len(train_rows)}（真实 {len(real)}/合成 {len(synthetic)}） LODO={len(docs)} 折", flush=True)

    # ---- LODO ----
    fold_scores, fold_rows = [], []
    for i, doc in enumerate(docs, 1):
        val = [r for r in real if r["doc_id"] == doc]
        fit_rows = synthetic + [r for r in real if r["doc_id"] != doc]
        rng = random.Random(args.seed + i)
        pairs = build_pairs(fit_rows, types, rng, args.neg_per_risk)
        started = time.time()
        print(f"  [fold {i}/{len(docs)}] 留出 {doc}（{len(val)} 条），训练对 {len(pairs)}", flush=True)
        model = fit(pairs, type_doc, tokenizer, args, device)
        fold_scores.append(score_rows(model, val, types, type_doc, tokenizer, args, device))
        fold_rows.extend(val)
        print(f"    用时 {time.time() - started:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    scores = np.concatenate(fold_scores, axis=0)
    cands = [[c["id"] for c in ranker.candidates(r["text"], 8)] for r in fold_rows]
    lodo, rank = evaluate(scores, fold_rows, types, cands), ranker_metrics(ranker, fold_rows, cands)
    print(f"\nLODO 交叉编码器 {lodo}", flush=True)
    print(f"LODO 向量检索   {rank}", flush=True)
    result = {
        "train": {"total": len(train_rows), "real": len(real), "synthetic": len(synthetic), "folds": len(docs)},
        "config": {k: v for k, v in vars(args).items() if k not in ("out", "report")},
        "lodo": {"cross_encoder": lodo, "type_ranker": rank},
    }

    # ---- 最终模型 ----
    if not args.skip_final:
        rng = random.Random(args.seed)
        pairs = build_pairs(train_rows, types, rng, args.neg_per_risk)
        print(f"\n训练最终模型（{len(pairs)} 对）", flush=True)
        model = fit(pairs, type_doc, tokenizer, args, device)
        for split in ("dev", "test"):
            rows = load_split(split)
            s = score_rows(model, rows, types, type_doc, tokenizer, args, device)
            c = [[x["id"] for x in ranker.candidates(r["text"], 8)] for r in rows]
            result[split] = {"cross_encoder": evaluate(s, rows, types, c), "type_ranker": ranker_metrics(ranker, rows, c)}
            print(f"{split} 交叉编码器 {result[split]['cross_encoder']}", flush=True)
            print(f"{split} 向量检索   {result[split]['type_ranker']}", flush=True)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        result["model_dir"] = str(Path(args.out).relative_to(ROOT))

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告 -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
