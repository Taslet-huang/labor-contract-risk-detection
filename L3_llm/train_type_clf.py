"""L3 类型判定：49 类判别式分类器（chinese-roberta + LoRA）。

用途：替代/补充 L3_llm/type_ranker.py 的向量候选筛选，把条款直接映射到风险类型。

标签：49 个风险类型 + NONE，共 50 类。
训练协议：
  - LODO：按 doc_id 留一合同交叉验证，每折只用「合成数据 + 其他真实合同」训练，
    被留出合同不参与训练、不参与选参；
  - 最终模型用 train 全量训练，dev/test 只评估一次；
  - 合成数据只出现在训练侧。

评测指标（与 type_ranker 同口径，只看 49 个风险类型，不含 NONE）：
  - risk_top1：金标风险条款上类型 top-1 准确率
  - recall@k：金标类型落在 top-k 的比例（k=1/3/5/8）
  - binary_acc：是否风险的二分类准确率（pred != NONE）
  - union@8：分类器 top-8 与向量检索 top-8 的并集召回，验证两者是否互补

用法：
  python L3_llm/train_type_clf.py                    # LODO + dev/test
  python L3_llm/train_type_clf.py --folds 2          # 冒烟，只跑前两折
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
OUT_DIR = HERE / "outputs" / "type_clf_lora"
REPORT = HERE / "outputs" / "type_clf_report.json"

NONE = "NONE"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_labels() -> list[str]:
    """id -> 类型名，NONE 固定在下标 0。"""
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    ids = sorted(rt["id"] for cat in tax["categories"] for rt in cat["risk_types"])
    return [NONE] + ids


def load_split(split: str) -> list[dict]:
    return [{**row, "split": split} for row in read_jsonl(DATA_DIR / f"{split}.jsonl")]


def type_of(row: dict) -> str:
    if int(row["label"]) != 1:
        return NONE
    return row.get("risk_type") or NONE


class ClauseDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int, label2id: dict[str, int]):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.label2id = label2id

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"], truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.label2id[type_of(row)], dtype=torch.long),
        }


def class_weights(rows: list[dict], label2id: dict[str, int]) -> torch.Tensor:
    """逆频率开方作为权重：49 类里 29 类不足 3 条，纯逆频率会把权重推到极端。"""
    counts = np.zeros(len(label2id), dtype=np.float64)
    for row in rows:
        counts[label2id[type_of(row)]] += 1
    weights = np.ones_like(counts)
    present = counts > 0
    weights[present] = np.sqrt(len(rows) / (len(label2id) * counts[present]))
    return torch.tensor(np.clip(weights, 0.2, 20.0), dtype=torch.float32)


def build_model(n_labels: int):
    model = AutoModelForSequenceClassification.from_pretrained(BASE_DIR, num_labels=n_labels)
    lora = LoraConfig(
        task_type="SEQ_CLS",
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
    )
    return get_peft_model(model, lora)


def fit(rows: list[dict], tokenizer, label2id: dict[str, int], args, device: torch.device):
    set_seed(args.seed)
    model = build_model(len(label2id)).to(device)
    loader = DataLoader(
        ClauseDataset(rows, tokenizer, args.max_len, label2id),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total = max(1, len(loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * 0.1), total)
    loss_fct = nn.CrossEntropyLoss(weight=class_weights(rows, label2id).to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fct(logits.float(), labels)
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
def predict_probs(model, rows: list[dict], tokenizer, label2id: dict[str, int], args, device) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        ClauseDataset(rows, tokenizer, args.max_len, label2id),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
    )
    out = []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)
        ).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, len(label2id)))


def rank_types(probs_row: np.ndarray, labels: list[str]) -> list[str]:
    """按分数排序的 49 个风险类型（NONE 不参与候选）。"""
    order = np.argsort(-probs_row)
    return [labels[i] for i in order if labels[i] != NONE]


def evaluate(probs: np.ndarray, rows: list[dict], labels: list[str], ranker_cands: list[list[str]] | None) -> dict:
    """risk_top1 / recall@k / binary_acc，可选并集召回。"""
    ks = (1, 3, 5, 8)
    hits = {k: 0 for k in ks}
    union_hits = {8: 0}
    union_sizes = []
    n_risk = 0
    top1_ok = 0
    binary_ok = 0
    for prob, row, cands in zip(probs, rows, ranker_cands or [[] for _ in rows]):
        gold = type_of(row)
        pred = labels[int(np.argmax(prob))]
        binary_ok += int((pred != NONE) == (int(row["label"]) == 1))
        if gold == NONE:
            continue
        n_risk += 1
        ranked = rank_types(prob, labels)
        top1_ok += int(ranked and ranked[0] == gold)
        for k in ks:
            hits[k] += int(gold in ranked[:k])
        if cands:
            merged = list(dict.fromkeys(ranked[:8] + list(cands)))
            union_sizes.append(len(merged))
            union_hits[8] += int(gold in merged)
    n = len(rows)
    return {
        "n": n,
        "n_risk": n_risk,
        "binary_acc": round(binary_ok / n, 4) if n else None,
        "risk_top1": round(top1_ok / n_risk, 4) if n_risk else None,
        **{f"recall@{k}": round(hits[k] / n_risk, 4) if n_risk else None for k in ks},
        "union@8": round(union_hits[8] / n_risk, 4) if n_risk and union_sizes else None,
        "union_size": round(sum(union_sizes) / len(union_sizes), 2) if union_sizes else None,
    }


def ranker_candidates(ranker, rows: list[dict], n: int = 8) -> list[list[str]]:
    return [[c["id"] for c in ranker.candidates(row["text"], n)] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="49 类判别式风险类型分类器")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--folds", type=int, default=0, help="只跑前 N 折（冒烟用，0 表示全部）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument("--skip-final", action="store_true", help="只跑 LODO，不训最终模型")
    args = parser.parse_args()

    from type_ranker import TypeRanker

    labels = load_labels()
    label2id = {name: i for i, name in enumerate(labels)}
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_rows = load_split("train")
    real = [r for r in train_rows if r.get("origin") in (None, "llm_annotated")]
    synthetic = [r for r in train_rows if r.get("origin") not in (None, "llm_annotated")]
    docs = sorted({r["doc_id"] for r in real})
    if args.folds:
        docs = docs[: args.folds]
    print(
        f"train {len(train_rows)} 条（真实 {len(real)} / 合成 {len(synthetic)}），"
        f"真实合同 {len(docs)} 份 -> LODO {len(docs)} 折；类别 {len(labels)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    ranker = TypeRanker(device=str(device))

    # ---- LODO：每折留出一份真实合同 ----
    fold_probs, fold_rows = [], []
    for i, doc in enumerate(docs, 1):
        val = [r for r in real if r["doc_id"] == doc]
        fit_rows = synthetic + [r for r in real if r["doc_id"] != doc]
        started = time.time()
        print(f"  [fold {i}/{len(docs)}] 留出 {doc}（{len(val)} 条），训练 {len(fit_rows)} 条", flush=True)
        model = fit(fit_rows, tokenizer, label2id, args, device)
        fold_probs.append(predict_probs(model, val, tokenizer, label2id, args, device))
        fold_rows.extend(val)
        print(f"    用时 {time.time() - started:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    all_probs = np.concatenate(fold_probs, axis=0)
    cands = ranker_candidates(ranker, fold_rows)
    lodo = evaluate(all_probs, fold_rows, labels, cands)
    ranker_recall = {"n_risk": sum(1 for r in fold_rows if type_of(r) != NONE)}
    ok = {k: 0 for k in (1, 3, 5, 8)}
    for row, c in zip(fold_rows, cands):
        gold = type_of(row)
        if gold == NONE:
            continue
        for k in ok:
            ok[k] += int(gold in c[:k])
    for k in ok:
        ranker_recall[f"recall@{k}"] = round(ok[k] / ranker_recall["n_risk"], 4)
    ranker_recall.pop("n", None)
    print(f"\nLODO 分类器   {lodo}", flush=True)
    print(f"LODO 向量检索 {ranker_recall}", flush=True)

    result = {
        "labels": labels,
        "train": {"total": len(train_rows), "real": len(real), "synthetic": len(synthetic), "folds": len(docs)},
        "config": {k: v for k, v in vars(args).items() if k not in ("out", "report")},
        "lodo": {"classifier": lodo, "type_ranker": ranker_recall},
    }

    # ---- 最终模型：train 全量训练，dev/test 各评一次 ----
    if not args.skip_final:
        print("\n训练最终模型（train 全量）", flush=True)
        model = fit(train_rows, tokenizer, label2id, args, device)
        for split in ("dev", "test"):
            rows = load_split(split)
            probs = predict_probs(model, rows, tokenizer, label2id, args, device)
            c = ranker_candidates(ranker, rows)
            clf = evaluate(probs, rows, labels, c)
            ok = {k: 0 for k in (1, 3, 5, 8)}
            n_risk = 0
            for row, cc in zip(rows, c):
                gold = type_of(row)
                if gold == NONE:
                    continue
                n_risk += 1
                for k in ok:
                    ok[k] += int(gold in cc[:k])
            rank_metrics = {"n": len(rows), "n_risk": n_risk,
                            **{f"recall@{k}": round(ok[k] / n_risk, 4) if n_risk else None for k in ok}}
            print(f"{split} 分类器   {clf}", flush=True)
            print(f"{split} 向量检索 {rank_metrics}", flush=True)
            result[split] = {"classifier": clf, "type_ranker": rank_metrics}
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
