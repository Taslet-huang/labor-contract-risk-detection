"""L1 中文风险初筛推理脚本。

用法：
  python L1_zh/predict.py --text "甲方有权随时调整乙方工作岗位和地点"
  python L1_zh/predict.py --input chinese_dataset_setup/data/final/test.jsonl --output L1_zh/outputs/pred.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "chinese-roberta-local"
ADAPTER_DIR = ROOT / "L1_zh" / "outputs" / "roberta_zh_lora"


def load_model(adapter_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForSequenceClassification.from_pretrained(BASE_DIR, num_labels=2)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict_texts(model, tokenizer, texts: list[str], max_len: int = 192) -> list[float]:
    device = next(model.parameters()).device
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
    ).to(device)
    logits = model(**enc).logits
    return torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="中文风险初筛推理")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--input", type=Path, default=None, help="jsonl，需含 text 字段")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not args.adapter.exists():
        raise SystemExit(f"缺少适配器: {args.adapter}，请先运行 train_lora.py --mode final")

    model, tokenizer = load_model(args.adapter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.text:
        prob = predict_texts(model, tokenizer, [args.text], args.max_len)[0]
        print(json.dumps({"text": args.text, "prob": round(prob, 6), "label": int(prob >= args.threshold)}, ensure_ascii=False))
        return

    if not args.input:
        raise SystemExit("请提供 --text 或 --input")

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    probs = predict_texts(model, tokenizer, [r["text"] for r in rows], args.max_len)

    out_path = args.output or (args.input.parent / f"{args.input.stem}_pred.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row, prob in zip(rows, probs):
            f.write(
                json.dumps(
                    {
                        "clause_id": row.get("clause_id"),
                        "doc_id": row.get("doc_id"),
                        "text": row["text"],
                        "prob": round(float(prob), 6),
                        "pred": int(prob >= args.threshold),
                        "label": row.get("label"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(rows)} -> {out_path}")


if __name__ == "__main__":
    main()
