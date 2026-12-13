"""NFEC 中文单语 L1：条款级风险初筛（不使用英文数据与英文底座）。

数据：data/nfec/clauses_{train,dev,test}.jsonl（由 s7_import_nfec.py 生成）
  - label=1：风险合同中被标注的致险条款
  - label=0：无风险合同的全部条款（合同级无风险 → 条款级弱负例）
  - label=-1：风险合同中未被标注的条款，训练与指标都不使用

两种输入配置：
  baseline  仅条款原文
  rag       条款原文 + Top-k 检索法条（法条名与条号 + 截断正文），用来检验 RAG 是否
            给条款级判定带来增益；检索结果会缓存到 data/nfec/law_top{k}.jsonl

指标：
  - 条款级 P/R/F1（阈值由 dev 选点，test 只报一次；同时给出 0.5 参考值）
  - 合同级二分类 F1（合同内 Top-n 条款均分）
  - 合同级三档（无/中/高）macro-F1，两个阈值在 dev 上搜索
  - 致险条款定位 hit@1 / hit@3（只在有金标致险条款的合同上算）

用法：
  python L1_zh/train_nfec.py --smoke
  python L1_zh/train_nfec.py --tag nfec_base
  python L1_zh/train_nfec.py --rag --tag nfec_rag
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "nfec"
BASE = ROOT / "chinese-roberta-local"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
LAW_INDEX = ROOT / "law_faiss.index"
LAW_CHUNKS = ROOT / "law_chunks.txt"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
MAX_LEN = 256
LEVELS = ["无风险", "中风险", "高风险"]


def load_clauses(split: str, labeled_only: bool = True) -> list[dict]:
    path = DATA_DIR / f"clauses_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"缺少 {path}，请先运行 python chinese_dataset_setup/src/s7_import_nfec.py")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if labeled_only:
        rows = [r for r in rows if r["label"] >= 0]
    return rows


class LawRetriever:
    """bge-small-zh-v1.5 + faiss 检索法条；faiss 的 C++ 接口打不开中文路径，用字节反序列化。"""

    def __init__(self, k: int = 3) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.k = k
        self.model = SentenceTransformer(str(BGE_DIR), device="cuda" if torch.cuda.is_available() else "cpu")
        self.index = faiss.deserialize_index(np.frombuffer(LAW_INDEX.read_bytes(), dtype="uint8"))
        self.lines = LAW_CHUNKS.read_text(encoding="utf-8").splitlines()

    def retrieve(self, texts: list[str], batch: int = 64) -> list[list[str]]:
        vecs = self.model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True)
        vecs = np.asarray(vecs, dtype="float32")
        _, idx = self.index.search(vecs, self.k)
        out: list[list[str]] = []
        for row in idx:
            laws = [self.lines[i] for i in row if 0 <= i < len(self.lines)]
            out.append(laws)
        return out


def attach_laws(items_by_split: dict[str, list[dict]], k: int, smoke: bool) -> None:
    """为每个条款挂上 Top-k 法条，结果缓存在 data/nfec/law_top{k}.jsonl。"""
    cache_path = DATA_DIR / f"law_top{k}.jsonl"
    cache: dict[str, list[str]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cache[obj["clause_id"]] = obj["laws"]
    todo = [it for items in items_by_split.values() for it in items if it["clause_id"] not in cache]
    if todo:
        retriever = LawRetriever(k)
        laws = retriever.retrieve([it["text"] for it in todo])
        with open(cache_path, "a", encoding="utf-8") as f:
            for it, law in zip(todo, laws):
                cache[it["clause_id"]] = law
                f.write(json.dumps({"clause_id": it["clause_id"], "laws": law}, ensure_ascii=False) + "\n")
        print(f"检索完成 {len(todo)} 条，缓存 {cache_path.name}", flush=True)
    for items in items_by_split.values():
        for it in items:
            it["laws"] = cache.get(it["clause_id"], [])


def compose_input(item: dict, use_rag: bool, law_chars: int = 80) -> str:
    if not use_rag:
        return item["text"]
    laws = item.get("laws") or []
    brief = "；".join(law[:law_chars] for law in laws)
    return f"{item['text']}\n相关法条：{brief}" if brief else item["text"]


class ClauseDataset(Dataset):
    def __init__(self, items: list[dict], tok, use_rag: bool, max_len: int = MAX_LEN) -> None:
        self.items = items
        self.tok = tok
        self.use_rag = use_rag
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        text = compose_input(item, self.use_rag)
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding="max_length")
        enc["labels"] = item["label"]
        return {k: torch.tensor(v) for k, v in enc.items()}


def predict(model, tok, items: list[dict], use_rag: bool, batch: int = 64) -> np.ndarray:
    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            enc = tok([compose_input(x, use_rag) for x in chunk], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(model.device)
            logits = model(**enc).logits
            probs.extend(torch.softmax(logits, -1)[:, 1].float().cpu().tolist())
    return np.asarray(probs, dtype="float32")


def binary_metrics(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> dict:
    pred = (probs >= thr).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "n": int(len(labels))}


def sweep_threshold(probs: np.ndarray, labels: np.ndarray) -> dict:
    best = {"f1": -1.0, "threshold": 0.5}
    for thr in np.arange(0.10, 0.96, 0.02):
        m = binary_metrics(probs, labels, float(thr))
        if m["f1"] > best["f1"]:
            best = {**m, "threshold": round(float(thr), 2)}
    return best


def contract_scores(items: list[dict], probs: np.ndarray, topn: int) -> tuple[list[str], np.ndarray, list[str], dict]:
    """按合同聚合：取合同内得分最高的 topn 条均值；同时返回金标三档与致险条款列表。"""
    docs: dict[str, dict] = {}
    for item, p in zip(items, probs):
        d = docs.setdefault(item["doc_id"], {"probs": [], "label": 0, "level": item["contract_level"],
                                             "toxic": [], "ordered": []})
        d["probs"].append(float(p))
        d["ordered"].append((float(p), item["clause_no"], item["label"]))
        if item["label"] == 1:
            d["toxic"].append(item["clause_no"])
    ids, scores, levels, hits1, hits3, loc_n = [], [], [], 0, 0, 0
    for doc_id, d in docs.items():
        top = sorted(d["probs"], reverse=True)[:topn]
        ids.append(doc_id)
        scores.append(float(np.mean(top)))
        levels.append(d["level"])
        if d["toxic"]:
            loc_n += 1
            ranked = [no for _, no, _ in sorted(d["ordered"], reverse=True, key=lambda x: x[0])]
            hits1 += 1 if ranked[0] in d["toxic"] else 0
            hits3 += 1 if set(ranked[:3]) & set(d["toxic"]) else 0
    return ids, np.asarray(scores), levels, {"hit@1": round(hits1 / loc_n, 4) if loc_n else 0.0,
                                             "hit@3": round(hits3 / loc_n, 4) if loc_n else 0.0, "n": loc_n}


def three_class(scores: np.ndarray, levels: list[str], t1: float, t2: float) -> dict:
    """按两个阈值把合同分映射到 无/中/高，返回 macro-F1 与混淆矩阵。"""
    gold = np.asarray([LEVELS.index(x) for x in levels])
    pred = np.where(scores < t1, 0, np.where(scores < t2, 1, 2))
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    acc = float((pred == gold).mean())
    return {"macro_f1": round(sum(f1s) / 3, 4), "accuracy": round(acc, 4),
            "per_class_f1": [round(x, 4) for x in f1s],
            "thresholds": [round(t1, 2), round(t2, 2)], "n": int(len(gold))}


def best_three_class(scores: np.ndarray, levels: list[str]) -> dict:
    best = {"macro_f1": -1.0}
    for t1 in np.arange(0.10, 0.91, 0.05):
        for t2 in np.arange(t1 + 0.05, 0.96, 0.05):
            m = three_class(scores, levels, float(t1), float(t2))
            if m["macro_f1"] > best["macro_f1"]:
                best = m
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rag", action="store_true", help="把 Top-k 检索法条拼进输入")
    parser.add_argument("--law-k", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="只用少量样本验证流程")
    parser.add_argument("--include-silver", action="store_true",
                        help="把 data/nfec/silver_train.jsonl 中 label=1 的银标加进 train（只加正例）")
    parser.add_argument("--neg-limit", type=int, default=0,
                        help="训练负例随机下采样上限（0=全部），用于 CPU 上的快速同协议对照")
    parser.add_argument("--silver-neg-limit", type=int, default=0,
                        help="银标负例采样上限（0=只用银标正例）；需配合 --include-silver")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    tag = args.tag or ("nfec_rag" if args.rag else "nfec_base")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = {split: load_clauses(split) for split in ("train", "dev", "test")}
    if args.neg_limit > 0:
        neg_idx = [i for i, x in enumerate(data["train"]) if x["label"] == 0]
        keep = set(random.Random(args.seed).sample(neg_idx, min(len(neg_idx), args.neg_limit)))
        data["train"] = [x for i, x in enumerate(data["train"]) if x["label"] == 1 or i in keep]
        print(f"负例下采样到 {len(keep)} 条（seed={args.seed}）", flush=True)
    silver_added = 0
    silver_neg_added = 0
    if args.include_silver:
        silver_path = DATA_DIR / "silver_train.jsonl"
        if not silver_path.exists():
            raise SystemExit(f"缺少 {silver_path}，请先运行 chinese_dataset_setup/src/s8_label_silver.py")
        seen = {x["clause_id"] for x in data["train"]}
        silver_rows = [r for r in (json.loads(line) for line in silver_path.read_text(encoding="utf-8").splitlines()
                                   if line.strip())
                       if r["clause_id"] not in seen]
        # 银标正例直接加入；银标负例只有显式给 --silver-neg-limit 才采样加入（对照实验用）
        silver_pos = [r for r in silver_rows if r["label"] == 1]
        data["train"].extend(silver_pos)
        silver_added = len(silver_pos)
        if args.silver_neg_limit > 0:
            silver_neg = [r for r in silver_rows if r["label"] == 0]
            picked = random.Random(args.seed).sample(silver_neg, min(len(silver_neg), args.silver_neg_limit))
            data["train"].extend(picked)
            silver_neg_added = len(picked)
    if args.smoke:
        for k in data:
            data[k] = data[k][:600]
    print({k: len(v) for k, v in data.items()}, flush=True)
    if silver_added:
        print(f"加入银标正例 {silver_added} 条、银标负例 {silver_neg_added} 条（dev/test 未动）", flush=True)
    pos = sum(x["label"] for x in data["train"])
    neg = len(data["train"]) - pos
    pos_weight = neg / max(pos, 1)
    print(f"train 正例 {pos} / 负例 {neg} / pos_weight {pos_weight:.1f}", flush=True)

    if args.rag:
        attach_laws(data, args.law_k, args.smoke)

    tok = AutoTokenizer.from_pretrained(str(BASE))
    model = AutoModelForSequenceClassification.from_pretrained(str(BASE), num_labels=2)
    from peft import LoraConfig, TaskType, get_peft_model

    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=32,
                     target_modules=["query", "value"], modules_to_save=["classifier"])
    model = get_peft_model(model, cfg)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = torch.tensor([1.0, pos_weight], device=outputs.logits.device)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
            return (loss, outputs) if return_outputs else loss

    targs = TrainingArguments(
        output_dir=str(OUT_DIR / f"{tag}_ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        report_to=[],
        dataloader_num_workers=0,
        seed=args.seed,
    )
    trainer = WeightedTrainer(
        model=model, args=targs,
        train_dataset=ClauseDataset(data["train"], tok, args.rag),
        data_collator=lambda batch: {k: torch.stack([b[k] for b in batch]) for k in batch[0]},
    )
    ckpt_dir = OUT_DIR / f"{tag}_ckpt"
    resume = None
    if ckpt_dir.exists():
        ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume = str(ckpts[-1])
            print(f"从断点恢复：{resume}", flush=True)
    trainer.train(resume_from_checkpoint=resume)

    probs = {split: predict(model, tok, data[split], args.rag) for split in ("dev", "test")}
    report: dict = {"config": "rag" if args.rag else "baseline", "law_k": args.law_k,
                    "max_len": MAX_LEN, "epochs": args.epochs, "train_size": len(data["train"]),
                    "silver_positives": silver_added,
                    "pos_weight": round(pos_weight, 2)}

    # 条款级：dev 选阈值，test 只报一次
    dev_labels = np.asarray([x["label"] for x in data["dev"]])
    test_labels = np.asarray([x["label"] for x in data["test"]])
    dev_best = sweep_threshold(probs["dev"], dev_labels)
    thr = dev_best["threshold"]
    report["clause"] = {
        "dev_best": dev_best,
        "test_at_dev_thr": binary_metrics(probs["test"], test_labels, thr),
        "test_at_0.5": binary_metrics(probs["test"], test_labels, 0.5),
    }

    # 合同级：二分类取 Top-n 均分，n 与阈值都在 dev 上选
    contract = {}
    for topn in (1, 3, 5):
        _, dev_s, dev_lv, _ = contract_scores(data["dev"], probs["dev"], topn)
        y_dev = np.asarray([1 if lv != "无风险" else 0 for lv in dev_lv])
        best = sweep_threshold(dev_s, y_dev)
        _, test_s, test_lv, loc = contract_scores(data["test"], probs["test"], topn)
        y_test = np.asarray([1 if lv != "无风险" else 0 for lv in test_lv])
        contract[f"top{topn}"] = {
            "dev_best": best,
            "test_at_dev_thr": binary_metrics(test_s, y_test, best["threshold"]),
            "three_class_dev_best": best_three_class(dev_s, dev_lv),
            "three_class_test": three_class(test_s, test_lv,
                                            *best_three_class(dev_s, dev_lv)["thresholds"]),
            "localization": loc,
        }
    report["contract"] = contract

    # 选合同级最优 topn（按 dev 二分类 F1）写入报告
    best_topn = max(contract, key=lambda k: contract[k]["dev_best"]["f1"])
    report["contract_best_topn"] = best_topn
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    model.save_pretrained(str(OUT_DIR / f"{tag}_lora"))
    tok.save_pretrained(str(OUT_DIR / f"{tag}_lora"))
    (OUT_DIR / f"{tag}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print("saved", OUT_DIR / f"{tag}_report.json", flush=True)


if __name__ == "__main__":
    main()
