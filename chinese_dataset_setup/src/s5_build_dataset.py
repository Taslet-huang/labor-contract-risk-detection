"""Step 5: 汇总人工/LLM 标注与增强数据，去重并按合同切分训练/验证/测试集。

输入 : data/annotated/annotated.jsonl（必需）
       data/augmented/augmented.jsonl（--include-augmented 时纳入）
输出 : data/final/{train,dev,test}.jsonl、dataset_stats.json
用法 : python src/s5_build_dataset.py --include-augmented
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from common import (
    ANNOTATED_DIR,
    AUGMENTED_DIR,
    FINAL_DIR,
    ensure_dirs,
    load_config,
    read_jsonl,
    value_counts,
    write_json,
    write_jsonl,
)

_PUNCT = re.compile(r"[\s，。；、,.;:：！？!?“”\"'（）()【】\[\]—\-]")


def dedup_key(text: str) -> str:
    return _PUNCT.sub("", text)


def unify(row: dict, origin: str) -> dict:
    risk_type = str(row.get("risk_type") or "NONE").upper()
    is_risk = bool(row.get("is_risk")) and risk_type != "NONE"
    return {
        "clause_id": row["clause_id"],
        "doc_id": row["doc_id"],
        "text": row["text"].strip(),
        "label": int(is_risk),
        "risk_type": risk_type if is_risk else "NONE",
        "risk_level": row.get("risk_level", "high" if is_risk else "none"),
        "category": row.get("category", ""),
        "law_refs": row.get("law_refs", []),
        "evidence": row.get("evidence", ""),
        "reason": row.get("reason", ""),
        "confidence": row.get("confidence"),
        "origin": origin,
        "industry": row.get("industry", "未知"),
        "contract_type": row.get("contract_type", "未知"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="构建最终数据集")
    parser.add_argument("--annotated", type=Path, default=ANNOTATED_DIR / "annotated.jsonl")
    parser.add_argument("--augmented", type=Path, default=AUGMENTED_DIR / "augmented.jsonl")
    parser.add_argument("--include-augmented", action="store_true", help="纳入合成增强数据（仅用于训练/验证）")
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    seed = cfg.get("pipeline", {}).get("random_seed", 42)

    rows: list[dict] = []
    for row in read_jsonl(args.annotated):
        if row.get("valid") and row.get("clause_id"):
            rows.append(unify(row, "llm_annotated"))
    if args.include_augmented:
        for row in read_jsonl(args.augmented):
            if row.get("valid") and row.get("clause_id"):
                rows.append(unify(row, "llm_augmented"))
    if not rows:
        raise SystemExit(f"没有可用数据: {args.annotated}，请先运行 s2_annotate.py")

    # 去重：同一文本只保留一条，人工/主力标注优先于合成数据
    order = {"llm_annotated": 0, "llm_augmented": 1}
    rows.sort(key=lambda r: order.get(r["origin"], 9))
    seen: set[str] = set()
    unique: list[dict] = []
    for row in rows:
        key = dedup_key(row["text"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)

    # 按合同切分，避免同一合同条款跨集合泄漏。
    # 合成增强数据只进训练集；dev/test 仅从主力标注合同中选取，避免评估虚高。
    all_docs = sorted({r["doc_id"] for r in unique})
    real_docs = sorted({r["doc_id"] for r in unique if r["origin"] == "llm_annotated"})
    rng = np.random.default_rng(seed)
    risk_sum: dict[str, list[int]] = {}
    for row in unique:
        acc = risk_sum.setdefault(row["doc_id"], [0, 0])
        acc[0] += row["label"]
        acc[1] += 1

    def ratio(doc: str) -> float:
        return risk_sum[doc][0] / risk_sum[doc][1]

    # 按风险比例排序后等距抽取，避免小数据集出现验证/测试集 0 风险样本
    ordered = sorted(real_docs, key=lambda d: (-ratio(d), rng.random()))
    n_docs = len(ordered)
    if n_docs >= 6:
        # 真实合同较少时保证 dev/test 至少各 2 份，避免评估集只有十条条款
        n_test = max(2, int(round(n_docs * args.test_ratio)))
        n_dev = max(2, int(round(n_docs * args.dev_ratio)))
    elif n_docs >= 3:
        n_test = n_dev = 1
    else:
        n_test = n_dev = 0

    def pick_evenly(count: int, pool: list[str]) -> list[str]:
        if count <= 0 or not pool:
            return []
        count = min(count, len(pool))
        # 去掉首尾极值，避免测试集固定取最高或最低风险合同
        positions = np.linspace(0, len(pool) - 1, count + 2)[1:-1]
        return [pool[min(len(pool) - 1, int(round(p)))] for p in positions]

    test_docs = set(pick_evenly(n_test, ordered))
    remaining = [d for d in ordered if d not in test_docs]
    dev_docs = set(pick_evenly(n_dev, remaining))
    # 其余合同（含全部合成增强合同）进入训练集
    train_docs = set(all_docs) - test_docs - dev_docs

    def take(docs: set[str]) -> list[dict]:
        return [r for r in unique if r["doc_id"] in docs]

    train, dev, test = take(train_docs), take(dev_docs), take(test_docs)

    write_jsonl(FINAL_DIR / "train.jsonl", train)
    write_jsonl(FINAL_DIR / "dev.jsonl", dev)
    write_jsonl(FINAL_DIR / "test.jsonl", test)

    def summarize(part: list[dict]) -> dict:
        return {
            "clauses": len(part),
            "docs": len({r["doc_id"] for r in part}),
            "risk_ratio": round(sum(r["label"] for r in part) / max(1, len(part)), 4),
            "level_distribution": value_counts(part, "risk_level"),
        }

    stats = {
        "total_unique": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "origin_distribution": value_counts(unique, "origin"),
        "risk_type_distribution": value_counts(unique, "risk_type"),
        "splits": {
            "train": summarize(train),
            "dev": summarize(dev),
            "test": summarize(test),
        },
    }
    write_json(FINAL_DIR / "dataset_stats.json", stats)

    print(f"去重后 {len(unique)} 条（原始 {len(rows)} 条）")
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        print(
            f"{name}: {len(part)} 条 / {len({r['doc_id'] for r in part})} 份合同 / "
            f"风险占比 {sum(r['label'] for r in part) / max(1, len(part)):.1%}"
        )
    print(f"输出目录: {FINAL_DIR}")


if __name__ == "__main__":
    main()
