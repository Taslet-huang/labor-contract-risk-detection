"""L1 中文风险初筛：chinese-roberta-wwm-ext + LoRA 迁移训练。

两种模式：
  cv    在 train 的真实合同上做留一合同交叉验证（LODO），每折训练集包含全部合成数据
  final 用 train 训练、dev 早停、test 最终评估，产出可复用适配器

用法：
  python L1_zh/train_lora.py --mode cv
  python L1_zh/train_lora.py --mode final
  python L1_zh/train_lora.py --mode all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "chinese-roberta-local"
DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"
OUT_DIR = ROOT / "L1_zh" / "outputs"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ClauseDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long),
        }


def build_model(seed: int):
    model = AutoModelForSequenceClassification.from_pretrained(BASE_DIR, num_labels=2)
    lora = LoraConfig(
        task_type="SEQ_CLS",
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora)
    return model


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


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    out = {
        "n": int(len(labels)),
        "pos_rate": float(labels.mean()) if len(labels) else 0.0,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }
    if len(np.unique(labels)) > 1:
        out["auroc"] = float(roc_auc_score(labels, probs))
    else:
        out["auroc"] = None
    out["confusion"] = confusion_matrix(labels, preds, labels=[0, 1]).tolist()
    return out


def train_one(
    train_rows: list[dict],
    val_rows: list[dict],
    tokenizer,
    args,
    pos_weight: float,
    max_epochs: int,
    patience: int,
    device: torch.device,
    log_prefix: str = "",
    use_best: bool = True,
) -> tuple[object, dict, int]:
    set_seed(args.seed)
    model = build_model(args.seed).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    train_loader = DataLoader(
        ClauseDataset(train_rows, tokenizer, args.max_len),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ClauseDataset(val_rows, tokenizer, args.max_len),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
    )

    total_steps = max(1, len(train_loader) * max_epochs) // args.grad_accum
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * 0.1), total_steps
    )
    loss_fct = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)

    best_state, best_f1, best_epoch, bad_epochs = None, -1.0, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fct(logits.float(), labels) / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            if step % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        labels_val, probs_val = predict(model, val_loader, device)
        metrics = compute_metrics(labels_val, probs_val, args.threshold)
        f1 = metrics["f1"]
        print(
            f"{log_prefix}epoch {epoch} loss {running / max(1, len(train_loader)):.4f} "
            f"val_f1 {f1:.4f} val_p {metrics['precision']:.4f} val_r {metrics['recall']:.4f}",
            flush=True,
        )
        # CV 时 held-out 合同不能参与选 epoch，否则指标虚高；只用最后一轮权重
        if use_best:
            if f1 > best_f1:
                best_f1, best_epoch, bad_epochs = f1, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"{log_prefix}early stop at epoch {epoch}", flush=True)
                    break

    if use_best and best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_f1": best_f1}, best_epoch


def summarize(folds: list[dict]) -> dict:
    keys = ["accuracy", "precision", "recall", "f1", "auroc"]
    out = {}
    for key in keys:
        vals = [f[key] for f in folds if f.get(key) is not None]
        if vals:
            out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="中文 RoBERTa + LoRA 风险初筛训练")
    parser.add_argument("--mode", choices=["cv", "final", "all"], default="all")
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-folds", type=int, default=0, help="仅调试用，限制 CV 折数")
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()

    if not BASE_DIR.exists():
        raise SystemExit(f"缺少中文底座: {BASE_DIR}，请先下载 chinese-roberta-wwm-ext")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.fp16 = bool(args.fp16 and device.type == "cuda")
    print(f"device={device} fp16={args.fp16} base={BASE_DIR}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)
    train_rows = read_jsonl(DATA_DIR / "train.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "dev.jsonl")
    test_rows = read_jsonl(DATA_DIR / "test.jsonl")
    print(
        f"train={len(train_rows)} dev={len(dev_rows)} test={len(test_rows)} "
        f"train_pos={sum(r['label'] for r in train_rows)}",
        flush=True,
    )

    report: dict = {"config": vars(args), "split": {"train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows)}}

    # ---------- 留一合同交叉验证 ----------
    if args.mode in {"cv", "all"}:
        real_docs = sorted({r["doc_id"] for r in train_rows if r.get("origin") == "llm_annotated"})
        if args.max_folds:
            real_docs = real_docs[: args.max_folds]
        print(f"LODO docs={len(real_docs)}: {real_docs}", flush=True)

        fold_metrics = []
        for i, doc in enumerate(real_docs, 1):
            set_seed(args.seed + i)
            val_rows = [r for r in train_rows if r["doc_id"] == doc]
            train_fold = [r for r in train_rows if r["doc_id"] != doc]
            pos = sum(r["label"] for r in train_fold)
            neg = len(train_fold) - pos
            pos_weight = neg / max(1, pos)
            t0 = time.time()
            model, info, _ = train_one(
                train_fold,
                val_rows,
                tokenizer,
                args,
                pos_weight=pos_weight,
                max_epochs=args.epochs,
                patience=args.epochs,
                device=device,
                log_prefix=f"[fold {i}/{len(real_docs)} {doc}] ",
                use_best=False,
            )
            loader = DataLoader(
                ClauseDataset(val_rows, tokenizer, args.max_len),
                batch_size=args.batch_size * 2,
                shuffle=False,
            )
            labels, probs = predict(model, loader, device)
            metrics = compute_metrics(labels, probs, args.threshold)
            metrics.update({"doc": doc, "pos_weight": round(pos_weight, 2), **info, "seconds": round(time.time() - t0, 1)})
            fold_metrics.append(metrics)
            print(
                f"[fold {i}] {doc} n={metrics['n']} f1={metrics['f1']:.4f} "
                f"p={metrics['precision']:.4f} r={metrics['recall']:.4f} auroc={metrics['auroc']}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

        report["cv"] = {"folds": fold_metrics, "summary": summarize(fold_metrics)}

    # ---------- 最终模型 ----------
    if args.mode in {"final", "all"}:
        pos = sum(r["label"] for r in train_rows)
        pos_weight = (len(train_rows) - pos) / max(1, pos)
        model, info, best_epoch = train_one(
            train_rows,
            dev_rows,
            tokenizer,
            args,
            pos_weight=pos_weight,
            max_epochs=args.epochs,
            patience=2,
            device=device,
            log_prefix="[final] ",
        )

        dev_loader = DataLoader(ClauseDataset(dev_rows, tokenizer, args.max_len), batch_size=32)
        test_loader = DataLoader(ClauseDataset(test_rows, tokenizer, args.max_len), batch_size=32)
        dev_labels, dev_probs = predict(model, dev_loader, device)
        test_labels, test_probs = predict(model, test_loader, device)
        dev_metrics = compute_metrics(dev_labels, dev_probs, args.threshold)
        test_metrics = compute_metrics(test_labels, test_probs, args.threshold)
        print(f"[final] dev  {json.dumps(dev_metrics, ensure_ascii=False)}", flush=True)
        print(f"[final] test {json.dumps(test_metrics, ensure_ascii=False)}", flush=True)

        adapter_dir = OUT_DIR / "roberta_zh_lora"
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        report["final"] = {
            "pos_weight": round(pos_weight, 2),
            **info,
            "dev": dev_metrics,
            "test": test_metrics,
            "adapter_dir": str(adapter_dir),
        }

        with open(OUT_DIR / "test_predictions.jsonl", "w", encoding="utf-8") as f:
            for row, prob in zip(test_rows, test_probs):
                f.write(
                    json.dumps(
                        {
                            "clause_id": row["clause_id"],
                            "doc_id": row["doc_id"],
                            "label": int(row["label"]),
                            "risk_type": row.get("risk_type"),
                            "prob": round(float(prob), 6),
                            "pred": int(prob >= args.threshold),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    with open(OUT_DIR / "eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"report -> {OUT_DIR / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
