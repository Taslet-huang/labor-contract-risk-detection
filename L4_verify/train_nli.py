"""在「条款-法条-是否违规」数据上微调法律 NLI 二分类器。

输入：L4_verify/data/nli_pairs_deepseek.jsonl（字段 clause_text / law_text / violates / split）
模型：chinese-roberta-wwm-ext + 二分类头（1 = 该法条可作为认定条款违法的依据）
切分：沿用数据自带的 train/dev/test（按 doc_id 切分，无合同重叠）
选参：dev F1 选最优 epoch 与阈值，test 只做最终报告

用法：
  python L4_verify/train_nli.py --epochs 5 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "chinese-roberta-local"
DEFAULT_DATA = ROOT / "L4_verify" / "data" / "nli_pairs_deepseek.jsonl"
DEFAULT_OUT = ROOT / "L4_verify" / "models" / "legal_nli"
REPORT_PATH = ROOT / "L4_verify" / "outputs" / "legal_nli_report.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


class PairDataset(Dataset):
    """条款为 premise，法条为 hypothesis，标签 1 = 支持违法认定。"""

    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["clause_text"],
            row["law_text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(row["violates"]), dtype=torch.long),
        }


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        labels.extend(batch["labels"].numpy())
    return np.array(labels), np.array(probs)


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    out = {
        "n": int(len(labels)),
        "pos_rate": round(float(labels.mean()), 4) if len(labels) else 0.0,
        "threshold": round(threshold, 3),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
    }
    if len(set(labels.tolist())) > 1:
        out["auc"] = round(float(roc_auc_score(labels, probs)), 4)
    return out


def tune_threshold(labels: np.ndarray, probs: np.ndarray) -> tuple[float, dict]:
    """在 dev 上按 F1 选阈值；只在有正负样本时调，避免过拟合到单一类别。"""
    best_t, best = 0.5, compute_metrics(labels, probs, 0.5)
    for t in np.arange(0.2, 0.81, 0.02):
        m = compute_metrics(labels, probs, float(t))
        if m["f1"] > best["f1"]:
            best_t, best = float(t), m
    return round(float(best_t), 2), best


def main() -> None:
    parser = argparse.ArgumentParser(description="微调法律 NLI 二分类器")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-encoder", default="", help="可选：用已有中文 NLI 的 encoder 初始化（如 StructBERT 权重目录）")
    parser.add_argument("--report", type=Path, default=REPORT_PATH, help="训练报告输出路径")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    rows = read_jsonl(args.data)
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(
        f"train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)} "
        f"正例率={np.mean([r['violates'] for r in train_rows]):.3f} device={args.device}",
        flush=True,
    )
    if not train_rows or not dev_rows:
        raise RuntimeError("train 或 dev 为空，检查数据切分")

    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_DIR, num_labels=2)
    if args.init_encoder:
        # 通用 NLI 的 checkpoint 键带 encoder. 前缀，只迁移 encoder，分类头仍随机初始化
        state = torch.load(str(Path(args.init_encoder) / "pytorch_model.bin"), map_location="cpu", weights_only=False)
        encoder = {
            ("bert." + k[len("encoder."):]) if k.startswith("encoder.") else k: v
            for k, v in state.items()
            if k.startswith("encoder.") or k.startswith("bert.")
        }
        missing, unexpected = model.load_state_dict(encoder, strict=False)
        print(f"encoder 初始化：加载 {len(encoder)} 个张量，缺失 {len(missing)}，多余 {len(unexpected)}", flush=True)
    model = model.to(args.device)

    train_loader = DataLoader(PairDataset(train_rows, tokenizer, args.max_len),
                              batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(PairDataset(dev_rows, tokenizer, args.max_len), batch_size=args.batch_size)
    test_loader = DataLoader(PairDataset(test_rows, tokenizer, args.max_len), batch_size=args.batch_size)

    pos = sum(r["violates"] for r in train_rows)
    neg = len(train_rows) - pos
    weight = torch.tensor([1.0, neg / max(pos, 1)], dtype=torch.float, device=args.device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(len(train_loader) * args.epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )

    best = {"f1": -1.0, "epoch": 0}
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total_loss = time.time(), 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            labels = batch["labels"].to(args.device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += float(loss.item())
        dev_labels, dev_probs = predict(model, dev_loader, args.device)
        dev_f1 = compute_metrics(dev_labels, dev_probs, 0.5)["f1"]
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(len(train_loader), 1), 4),
            "dev_f1_at_0.5": dev_f1,
            "seconds": round(time.time() - started, 1),
        })
        print(f"epoch {epoch}: loss {total_loss / max(len(train_loader), 1):.4f} dev F1@0.5 {dev_f1:.4f}", flush=True)
        if dev_f1 > best["f1"]:
            best = {"f1": dev_f1, "epoch": epoch}
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)

    # 重新加载最优 epoch，在 dev 上调阈值，test 只报告
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(args.device)
    dev_labels, dev_probs = predict(model, dev_loader, args.device)
    threshold, dev_metrics = tune_threshold(dev_labels, dev_probs)
    test_labels, test_probs = predict(model, test_loader, args.device)

    report = {
        "data": str(args.data),
        "weights": str(args.out),
        "seed": args.seed,
        "epochs": args.epochs,
        "max_len": args.max_len,
        "best_epoch": best["epoch"],
        "class_weight": round(neg / max(pos, 1), 4),
        "threshold": threshold,
        "dev": dev_metrics,
        "test": compute_metrics(test_labels, test_probs, threshold),
        "test_at_0.5": compute_metrics(test_labels, test_probs, 0.5),
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n最优 epoch {best['epoch']}，dev 阈值 {threshold}，dev F1 {dev_metrics['f1']}")
    print(f"test  P {report['test']['precision']} R {report['test']['recall']} F1 {report['test']['f1']}")
    print(f"权重 -> {args.out}")
    print(f"报告 -> {args.report}")


if __name__ == "__main__":
    main()
