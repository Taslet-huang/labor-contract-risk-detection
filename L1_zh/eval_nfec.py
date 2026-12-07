"""NFEC L1 诊断：加载已训练权重，比较「严格负例」与「放宽负例」两种口径。

严格口径（训练口径）：负例只取无风险合同的条款，风险合同中未标注的条款不参与。
放宽口径：把风险合同中未标注的条款也当作负例，更接近真实上线时的误报率。
两者共用同一权重，只改评测集，用来量化 NFEC 标签口径带来的乐观偏差。

用法：
  python L1_zh/eval_nfec.py --weights L1_zh/outputs/nfec_base_lora
  python L1_zh/eval_nfec.py --weights L1_zh/outputs/nfec_rag_lora --rag
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nfec import (  # noqa: E402
    OUT_DIR, attach_laws, binary_metrics, contract_scores, load_clauses, predict, sweep_threshold,
)


def load_model(weights: str):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(weights).to(
        "cuda" if torch.cuda.is_available() else "cpu").eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--rag", action="store_true", help="输入拼接检索法条（与训练配置一致）")
    parser.add_argument("--law-k", type=int, default=3)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    tag = args.tag or Path(args.weights).name.removesuffix("_lora") + "_diag"

    tok = AutoTokenizer.from_pretrained(args.weights)
    model = load_model(args.weights)
    out: dict = {"weights": args.weights, "rag": args.rag}

    for split in ("dev", "test"):
        strict = load_clauses(split)
        if args.rag:
            attach_laws({split: strict}, args.law_k, False)
        probs = predict(model, tok, strict, args.rag)
        labels = np.asarray([x["label"] for x in strict])
        best = sweep_threshold(probs, labels)
        entry = {"strict_best": best, "strict_at_0.5": binary_metrics(probs, labels),
                 "contract_top3": {}}
        for topn in (1, 3, 5):
            _, s, lv, loc = contract_scores(strict, probs, topn)
            y = np.asarray([1 if x != "无风险" else 0 for x in lv])
            entry["contract_top3"][f"top{topn}"] = {**sweep_threshold(s, y), "localization": loc}

        # 放宽口径：风险合同中未标注的条款计为负例
        relaxed = load_clauses(split, labeled_only=False)
        if args.rag:
            attach_laws({split: relaxed}, args.law_k, False)
        probs_r = predict(model, tok, relaxed, args.rag)
        labels_r = np.asarray([1 if x["label"] == 1 else 0 for x in relaxed])
        entry["relaxed_best"] = sweep_threshold(probs_r, labels_r)
        entry["relaxed_at_strict_thr"] = binary_metrics(probs_r, labels_r, best["threshold"])
        out[split] = entry
        print(split, json.dumps(entry, ensure_ascii=False), flush=True)

    path = OUT_DIR / f"{tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
