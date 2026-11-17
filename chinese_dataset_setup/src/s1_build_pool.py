"""Step 1: 原始合同 → 清洗切分 → 条款池 → 聚类 + 分层抽样。

对应论文 1 的第 1 步（聚类分析 + 分层抽样），把标注单元从整份合同下沉到条款：
  1. 读取 data/raw/ 下的 .json / .jsonl / .txt 合同文本；
  2. 清洗并按“第X条”等序号切分为条款；
  3. TF-IDF 字符 n-gram + KMeans 聚类，按簇比例分层抽样，降低标注冗余。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from common import (
    PROCESSED_DIR,
    SAMPLED_DIR,
    ensure_dirs,
    load_config,
    load_raw_docs,
    split_clauses,
    value_counts,
    write_json,
    write_jsonl,
)


def build_clauses(docs: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for doc in docs:
        clauses = split_clauses(doc["text"])
        for i, clause in enumerate(clauses):
            rows.append(
                {
                    "clause_id": f"{doc['doc_id']}-C{i:03d}",
                    "doc_id": doc["doc_id"],
                    "text": clause,
                    "industry": doc.get("industry", "未知"),
                    "contract_type": doc.get("contract_type", "未知"),
                    "source": doc.get("source", "unknown"),
                }
            )
    return rows


def stratified_sample(rows: list[dict], k: int, n: int, seed: int) -> list[dict]:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_features=30000
    )
    matrix = vectorizer.fit_transform([row["text"] for row in rows])
    k = max(1, min(k, len(rows)))
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(matrix)

    buckets: dict[int, list[dict]] = defaultdict(list)
    for row, label in zip(rows, labels):
        row["cluster"] = int(label)
        buckets[int(label)].append(row)

    # 条款总数不超过目标抽样量时全部保留，但仍保留聚类标签便于观察分布
    if len(rows) <= n:
        return sorted(rows, key=lambda r: (r["cluster"], r["clause_id"]))

    total = len(rows)
    share = {lab: n * len(items) / total for lab, items in buckets.items()}
    quota = {lab: max(1, min(int(round(share[lab])), len(buckets[lab]))) for lab in buckets}

    guard = 0
    while sum(quota.values()) > n and guard < 10000:
        lab = max(quota, key=lambda x: quota[x] - share[x])
        if quota[lab] <= 1:
            break
        quota[lab] -= 1
        guard += 1
    guard = 0
    while sum(quota.values()) < n and guard < 10000:
        lab = max(quota, key=lambda x: len(buckets[x]) - quota[x])
        if quota[lab] >= len(buckets[lab]):
            break
        quota[lab] += 1
        guard += 1

    rng = np.random.default_rng(seed)
    sampled: list[dict] = []
    for lab, items in buckets.items():
        size = min(quota[lab], len(items))
        picked = rng.choice(len(items), size=size, replace=False)
        sampled.extend(items[i] for i in picked)
    return sorted(sampled, key=lambda r: (r["cluster"], r["clause_id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗切分 + 聚类分层抽样")
    parser.add_argument("--raw-dir", type=Path, default=None, help="原始数据目录，默认 data/raw")
    parser.add_argument("--sample-size", type=int, default=None, help="抽样条款数")
    parser.add_argument("--cluster-k", type=int, default=None, help="聚类簇数")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    pipeline = cfg.get("pipeline", {})
    n = args.sample_size or pipeline.get("sample_size", 200)
    k = args.cluster_k or pipeline.get("cluster_k", 8)
    seed = pipeline.get("random_seed", 42)

    from common import RAW_DIR

    docs = load_raw_docs(args.raw_dir or RAW_DIR)
    if not docs:
        raise SystemExit(f"未找到原始数据，请将合同文本放入 {RAW_DIR}")

    rows = build_clauses(docs)
    write_jsonl(PROCESSED_DIR / "clauses.jsonl", rows)

    sampled = stratified_sample(rows, k=k, n=n, seed=seed)
    write_jsonl(SAMPLED_DIR / "sampled.jsonl", sampled)

    stats = {
        "docs": len(docs),
        "clauses": len(rows),
        "sampled": len(sampled),
        "clusters": len(Counter(r["cluster"] for r in sampled)),
        "cluster_distribution": dict(
            sorted(Counter(r["cluster"] for r in sampled).items())
        ),
        "industry_distribution": value_counts(rows, "industry"),
        "source_distribution": value_counts(rows, "source"),
    }
    write_json(PROCESSED_DIR / "pool_stats.json", stats)
    print(
        f"完成：{len(docs)} 份合同 → {len(rows)} 条条款 → 抽样 {len(sampled)} 条"
        f"（{stats['clusters']} 个簇）"
    )
    print(f"条款池: {PROCESSED_DIR / 'clauses.jsonl'}")
    print(f"抽样集: {SAMPLED_DIR / 'sampled.jsonl'}")


if __name__ == "__main__":
    main()
