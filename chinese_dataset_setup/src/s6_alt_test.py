"""Step 6: alt-test —— 用统计检验回答“LLM 标注能否达到人类标注水平”。

流程（对应论文 3 的思路）：
  1. export：从主力标注结果中分层抽取 50 条，生成人工标注表（3 名标注员）；
  2. 人工填写 CSV 的 annotator_1/2/3 三列（填风险类型 id 或 NONE）；
  3. report：计算人类之间 Fleiss' Kappa、LLM 与人类多数投票的一致率与
     Cohen's Kappa，并用置换检验给出 p 值。

用法：
  python src/s6_alt_test.py export --n 50
  python src/s6_alt_test.py report
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np

from common import (
    ALT_TEST_DIR,
    ANNOTATED_DIR,
    cohen_kappa,
    ensure_dirs,
    load_config,
    read_jsonl,
    write_json,
    write_jsonl,
)

FIELDS = [
    "item_id",
    "clause_id",
    "text",
    "pred_risk_type",
    "pred_risk_level",
    "pred_confidence",
    "annotator_1",
    "annotator_2",
    "annotator_3",
    "notes",
]


def fleiss_kappa(ratings: list[list[str]]) -> float:
    if not ratings:
        return 0.0
    labels = sorted({label for row in ratings for label in row})
    n_items = len(ratings)
    n_raters = len(ratings[0])
    counts = np.zeros((n_items, len(labels)))
    index = {lab: i for i, lab in enumerate(labels)}
    for i, row in enumerate(ratings):
        for label in row:
            counts[i, index[label]] += 1
    p_i = (np.sum(counts**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_j = np.sum(counts, axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j**2))
    return 0.0 if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def majority(labels: list[str]) -> str:
    counts = Counter(labels)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return "TIE"
    return top[0][0]


def cmd_export(args) -> None:
    ensure_dirs()
    rows = [r for r in read_jsonl(args.input) if r.get("valid") and r.get("risk_type")]
    if not rows:
        raise SystemExit(f"没有可用标注结果: {args.input}")
    cfg = load_config()
    rng = random.Random(cfg.get("pipeline", {}).get("random_seed", 42))

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["risk_type"], []).append(row)
    for items in groups.values():
        rng.shuffle(items)

    picked: list[dict] = []
    keys = sorted(groups)
    while len(picked) < min(args.n, len(rows)) and keys:
        for key in list(keys):
            if groups[key] and len(picked) < args.n:
                picked.append(groups[key].pop())
            elif not groups[key]:
                keys.remove(key)
    rng.shuffle(picked)

    sheet = ALT_TEST_DIR / "human_sheet.csv"
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(picked, 1):
            writer.writerow(
                {
                    "item_id": f"ALT{i:03d}",
                    "clause_id": row["clause_id"],
                    "text": row["text"],
                    "pred_risk_type": row["risk_type"],
                    "pred_risk_level": row.get("risk_level", ""),
                    "pred_confidence": row.get("confidence", ""),
                    "annotator_1": "",
                    "annotator_2": "",
                    "annotator_3": "",
                    "notes": "",
                }
            )
    write_jsonl(ALT_TEST_DIR / "alt_sample.jsonl", picked)
    print(f"已导出 {len(picked)} 条到 {sheet}")
    print("请 3 名标注员独立填写 annotator_1/2/3 列（风险类型 id 或 NONE），不要参考 pred 列。")


def cmd_report(args) -> None:
    if not args.sheet.exists():
        raise SystemExit(f"未找到标注表: {args.sheet}，请先运行 export")
    with open(args.sheet, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    clean = []
    for row in rows:
        labels = [(row.get(f"annotator_{i}") or "").strip().upper() for i in (1, 2, 3)]
        pred = (row.get("pred_risk_type") or "").strip().upper()
        if all(labels) and pred:
            clean.append({"pred": pred, "human": labels})
    if not clean:
        raise SystemExit("标注表尚未填写完整，需要 3 列都有值且 pred 列非空")

    ratings = [item["human"] for item in clean]
    human_majority = [majority(item["human"]) for item in clean]
    valid_idx = [i for i, m in enumerate(human_majority) if m != "TIE"]
    pred = [clean[i]["pred"] for i in valid_idx]
    maj = [human_majority[i] for i in valid_idx]
    human_flat = [lab for item in ratings for lab in item]

    accuracy = sum(a == b for a, b in zip(pred, maj)) / max(1, len(valid_idx))
    rng = np.random.default_rng(load_config().get("pipeline", {}).get("random_seed", 42))
    null = []
    for _ in range(5000):
        shuffled = list(maj)
        rng.shuffle(shuffled)
        null.append(sum(a == b for a, b in zip(pred, shuffled)) / max(1, len(valid_idx)))
    p_value = (sum(x >= accuracy for x in null) + 1) / (len(null) + 1)

    pair_kappas = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a = [item["human"][i] for item in clean]
            b = [item["human"][j] for item in clean]
            pair_kappas[f"a{i + 1}_a{j + 1}"] = round(cohen_kappa(a, b), 4)

    binary_pred = [p != "NONE" for p in pred]
    binary_human = [m != "NONE" for m in maj]

    report = {
        "n_items": len(rows),
        "n_used": len(clean),
        "n_ties_excluded": len(clean) - len(valid_idx),
        "human_label_distribution": dict(Counter(human_flat).most_common()),
        "llm_label_distribution": dict(Counter(pred).most_common()),
        "fleiss_kappa_human": round(fleiss_kappa(ratings), 4),
        "pairwise_cohen_kappa": pair_kappas,
        "llm_vs_majority": {
            "accuracy": round(accuracy, 4),
            "cohen_kappa": round(cohen_kappa(pred, maj), 4),
            "binary_accuracy": round(
                sum(a == b for a, b in zip(binary_pred, binary_human)) / max(1, len(valid_idx)), 4
            ),
            "permutation_p_value": round(p_value, 5),
            "permutation_rounds": len(null),
        },
        "interpretation": (
            "p < 0.05 表示 LLM 与人类多数投票的一致程度显著高于随机水平；"
            "Kappa > 0.6 通常视为较强一致性，0.4-0.6 为中等。"
        ),
    }
    write_json(ALT_TEST_DIR / "alt_test_report.json", report)

    print(f"样本 {report['n_used']} 条（剔除平票 {report['n_ties_excluded']} 条）")
    print(f"人类三标注员 Fleiss' Kappa: {report['fleiss_kappa_human']:.3f}")
    print(f"人类两两 Cohen's Kappa: {pair_kappas}")
    print(
        f"LLM vs 人类多数投票：准确率 {accuracy:.2%}，"
        f"Kappa {report['llm_vs_majority']['cohen_kappa']:.3f}，"
        f"置换检验 p = {p_value:.4f}"
    )
    print(f"报告: {ALT_TEST_DIR / 'alt_test_report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="alt-test 标注可靠性验证")
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export", help="导出人工标注表")
    p_export.add_argument("--input", type=Path, default=ANNOTATED_DIR / "annotated.jsonl")
    p_export.add_argument("--n", type=int, default=50)
    p_export.set_defaults(func=cmd_export)

    p_report = sub.add_parser("report", help="计算一致性与显著性")
    p_report.add_argument("--sheet", type=Path, default=ALT_TEST_DIR / "human_sheet.csv")
    p_report.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
