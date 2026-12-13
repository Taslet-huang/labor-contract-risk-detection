"""训练 Self-RAG 的可学习检索门（与部署人群一致的口径）。

关键设计（修正前一版的两个缺陷）：
  1. 人群一致：只在「风险合同的条款」上训练/评估，取每份合同 L1 分数 Top-3，
     与流水线里检索门实际看到的条款一致；无风险合同不会进入检索环节，不参与。
  2. 标签来自金标：Top-3 条款的 clause_no 落在 toxic_clause_nos 内 → 1（值得取法条），否则 0。
     不使用银标，避免把补标噪声带进门。
  3. 不去重：同一模板条款在不同合同里出现属于正常样本，保留原分布。
  4. 分数缓存：L1 打分结果写入 jsonl（clause_id → score），断点续跑、改特征无需重推。

特征与推理端共用 pipeline.gate_features，保证训练/推理口径一致。

用法：
  python L3_local/train_gate.py --limit-contracts 5 --tag gate_smoke
  python L3_local/train_gate.py --tag gate_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_local"))
from pipeline import (DATA_DIR, GATE_FEATURE_NAMES, L1Scorer, gate_features,  # noqa: E402
                      load_contracts, load_taxonomy)

OUT_DIR = ROOT / "L3_local" / "models"
CACHE_PATH = OUT_DIR / "score_cache.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ScoreCache:
    """clause_id → L1 分数 的磁盘缓存，追加写，崩溃可续。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, float] = {}
        for r in read_jsonl(path):
            self.data[r["clause_id"]] = float(r["score"])
        self._fh = path.open("a", encoding="utf-8")

    def get(self, cid: str) -> float | None:
        return self.data.get(cid)

    def put_many(self, items: list[tuple[str, float]]) -> None:
        for cid, s in items:
            if cid in self.data:
                continue
            self.data[cid] = float(s)
            self._fh.write(json.dumps({"clause_id": cid, "score": round(float(s), 6)}) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def build_population(contracts: dict[str, dict], split: str) -> list[dict]:
    """风险合同的全部条款，附带金标致险标记。"""
    rows = read_jsonl(DATA_DIR / f"clauses_{split}.jsonl")
    risk = {cid for cid, c in contracts.items()
            if c["split"] == split and c.get("toxic_clause_nos")}
    out = []
    for r in rows:
        if r["doc_id"] not in risk:
            continue
        c = contracts[r["doc_id"]]
        out.append({"clause_id": r["clause_id"], "doc_id": r["doc_id"],
                    "clause_no": r["clause_no"], "text": r["text"],
                    "toxic": 1 if r["clause_no"] in set(c["toxic_clause_nos"]) else 0})
    return out


def score_all(rows: list[dict], scorer: L1Scorer, cache: ScoreCache) -> None:
    todo = [r for r in rows if cache.get(r["clause_id"]) is None]
    print(f"  待打分 {len(todo)} / {len(rows)} 条（其余命中缓存）", flush=True)
    step = 256
    for i in range(0, len(todo), step):
        chunk = todo[i:i + step]
        scores = scorer.score([r["text"] for r in chunk])
        cache.put_many([(r["clause_id"], s) for r, s in zip(chunk, scores)])
        print(f"  打分进度 {min(i + step, len(todo))}/{len(todo)}", flush=True)
    for r in rows:
        r["score"] = cache.get(r["clause_id"])


def top3_rows(rows: list[dict]) -> list[dict]:
    """每份合同取 L1 分数 Top-3，作为检索门实际看到的人群。"""
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc_id"], []).append(r)
    out = []
    for doc, rs in by_doc.items():
        for r in sorted(rs, key=lambda x: x["score"], reverse=True)[:3]:
            out.append(r)
    return out


def rule_skip(text: str, score: float, types: list[dict], score_min: float = 0.30) -> bool:
    kw_hits = sum(1 for t in types for kw in t.get("keywords", []) if kw in text)
    return kw_hits == 0 and score < score_min


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--base-model", default="chinese-roberta-local")
    parser.add_argument("--limit-contracts", type=int, default=0)
    parser.add_argument("--tag", default="gate_v2")
    args = parser.parse_args()

    from joblib import dump
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    types, _ = load_taxonomy()
    contracts = load_contracts()

    train_rows = build_population(contracts, "train")
    dev_rows = build_population(contracts, "dev")
    if args.limit_contracts:
        keep_tr = {c["contract_id"] for c in contracts.values()
                   if c["split"] == "train" and c.get("toxic_clause_nos")}
        keep_tr = set(sorted(keep_tr)[: args.limit_contracts])
        keep_dv = {c["contract_id"] for c in contracts.values()
                   if c["split"] == "dev" and c.get("toxic_clause_nos")}
        keep_dv = set(sorted(keep_dv)[: max(args.limit_contracts // 2, 1)])
        train_rows = [r for r in train_rows if r["doc_id"] in keep_tr]
        dev_rows = [r for r in dev_rows if r["doc_id"] in keep_dv]

    print(f"风险合同条款：train {len(train_rows)} 条 / dev {len(dev_rows)} 条", flush=True)
    scorer = L1Scorer(args.weights, args.base_model)
    cache = ScoreCache(CACHE_PATH)
    try:
        score_all(train_rows, scorer, cache)
        score_all(dev_rows, scorer, cache)
    finally:
        cache.close()

    tr = top3_rows(train_rows)
    dv = top3_rows(dev_rows)
    print(f"门人群（Top-3）：train {len(tr)} 条（正例 {sum(r['toxic'] for r in tr)}）/"
          f"dev {len(dv)} 条（正例 {sum(r['toxic'] for r in dv)}）", flush=True)

    x = np.asarray([gate_features(r["text"], r["score"], types) for r in tr], dtype="float32")
    y = np.asarray([r["toxic"] for r in tr], dtype="int8")
    xd = np.asarray([gate_features(r["text"], r["score"], types) for r in dv], dtype="float32")
    yd = np.asarray([r["toxic"] for r in dv], dtype="int8")

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
    ])
    clf.fit(x, y)

    prob = clf.predict_proba(xd)[:, 1]
    best = (-1.0, 0.5, None)
    for thr in np.arange(0.05, 0.96, 0.01):
        pred = (prob >= thr).astype(int)
        m = prf(int(((pred == 1) & (yd == 1)).sum()),
                int(((pred == 1) & (yd == 0)).sum()),
                int(((pred == 0) & (yd == 1)).sum()))
        if m["f1"] > best[0]:
            best = (m["f1"], float(thr), m)

    thr = best[1]
    pred = (prob >= thr).astype(int)
    learned = prf(int(((pred == 1) & (yd == 1)).sum()),
                  int(((pred == 1) & (yd == 0)).sum()),
                  int(((pred == 0) & (yd == 1)).sum()))

    need_rule = np.asarray([not rule_skip(r["text"], r["score"], types) for r in dv], dtype=int)
    rule = prf(int(((need_rule == 1) & (yd == 1)).sum()),
               int(((need_rule == 1) & (yd == 0)).sum()),
               int(((need_rule == 0) & (yd == 1)).sum()))

    meta = {
        "tag": args.tag,
        "model": f"L3_local/models/{args.tag}.pkl",
        "population": "风险合同 Top-3 条款",
        "features": GATE_FEATURE_NAMES,
        "train_rows": len(tr), "train_pos": int(y.sum()),
        "dev_rows": len(dv), "dev_pos": int(yd.sum()),
        "threshold": round(thr, 4),
        "dev_learned": learned,
        "dev_rule": rule,
        "dev_skip_rate": {"learned": round(float((pred == 0).mean()), 4),
                          "rule": round(float((need_rule == 0).mean()), 4)},
        "coef": {k: round(float(v), 4) for k, v in
                 zip(GATE_FEATURE_NAMES, clf.named_steps["lr"].coef_[0])},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump(clf, OUT_DIR / f"{args.tag}.pkl")
    (OUT_DIR / f"{args.tag}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
