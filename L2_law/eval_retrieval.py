"""L2 检索层离线评测：不调用任何 LLM，只衡量金标法条命中率。

用法：
  python L2_law/eval_retrieval.py                 # dense / hybrid / hybrid_rerank 全比
  python L2_law/eval_retrieval.py --modes dense   # 只测一个
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_llm"))
sys.path.insert(0, str(ROOT / "L2_law"))

from l3_pipeline import _cn2int, build_retriever  # noqa: E402

TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
ARTICLE_RE = re.compile(r"第([一二三四五六七八九十百千零〇0-9]+)条")
LAW_RE = re.compile(r"《([^》]+)》")


def load_refs() -> dict[str, list[tuple[str, int]]]:
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    refs: dict[str, list[tuple[str, int]]] = {}
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            items = []
            for ref in rt.get("law_refs", []):
                m = ARTICLE_RE.search(ref)
                if m:
                    items.append((ref[: m.start()].strip() or "劳动合同法", _cn2int(m.group(1))))
            refs[rt["id"]] = items
    return refs


def load_rows() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        path = ROOT / "chinese_dataset_setup" / "data" / "final" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("origin") in (None, "llm_annotated"):
                rows.append(r)
    return rows


def chunk_key(text: str) -> tuple[str, int] | None:
    law = LAW_RE.search(text)
    art = ARTICLE_RE.search(text[:60])
    if not (law and art):
        return None
    return law.group(1), _cn2int(art.group(1))


def name_match(a: str, b: str) -> bool:
    return a in b or b in a


def evaluate(retriever, rows, refs, k_max: int = 5) -> dict:
    stats = {3: [0, 0], 5: [0, 0]}
    for r in rows:
        if int(r["label"]) != 1:
            continue
        gold = refs.get(r.get("risk_type", ""), [])
        if not gold:
            continue
        hits = []
        for item in retriever.search(r["text"], k_max):
            key = chunk_key(item["text"])
            hits.append(key)
        for k in stats:
            stats[k][1] += 1
            ok = any(
                h and name_match(law, h[0]) and num == h[1]
                for law, num in gold
                for h in hits[:k]
            )
            stats[k][0] += int(ok)
    return {f"hit@{k}": round(ok / n, 4) for k, (ok, n) in stats.items()}, stats[3][1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["dense", "hybrid", "hybrid_rerank"])
    args = parser.parse_args()

    rows = load_rows()
    refs = load_refs()
    print(f"真实条款 {len(rows)} 条，风险条款 {sum(int(r['label']) == 1 for r in rows)} 条", flush=True)
    for mode in args.modes:
        try:
            retriever = build_retriever(mode)
            metrics, n = evaluate(retriever, rows, refs)
            print(f"{mode:14s} n={n:3d} {metrics}", flush=True)
        except Exception as exc:
            print(f"{mode:14s} 失败: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
