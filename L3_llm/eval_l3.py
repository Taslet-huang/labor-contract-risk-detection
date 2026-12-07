"""L3 基线对比：无检索（纯零样本） vs RAG Top-3 vs RAG Top-5。

评估集为全部真实标注条款（train 真实部分 + dev + test，共 125 条），
L3 不训练，因此不存在训练集泄漏。

指标：
  json_valid_rate      JSON 解析成功率
  binary P/R/F1        风险二分类
  type_exact           风险类型完全命中率（含 NONE）
  type_acc_on_risk     真实有风险样本上的类型命中率
  ref_valid_rate       引用条号全部出现在检索结果中的比例（仅 RAG）
  evidence_hit_rate    证据为原文子串的比例（仅预测有风险的样本）
  avg_latency          单条平均耗时

用法：python L3_llm/eval_l3.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import config  # noqa: E402
from l3_pipeline import OUT_DIR, run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_eval_rows() -> list[dict]:
    rows = []
    for split in ("train", "dev", "test"):
        for row in read_jsonl(DATA_DIR / f"{split}.jsonl"):
            if row.get("origin") not in (None, "llm_annotated"):
                continue  # 只用真实标注，排除合成条款
            rows.append({**row, "split": split})
    return rows


def summarize(results: list[dict], split: str | None = None) -> dict:
    subset = [r for r in results if split is None or r["split"] == split]
    if not subset:
        return {}
    labels = [r["gold_label"] for r in subset]
    preds = [r["is_risk"] for r in subset]
    type_hits = [int(r["risk_type"] == r["gold_type"]) for r in subset]
    risk_rows = [r for r in subset if r["gold_label"] == 1]
    refs_rows = [r for r in subset if r["refs_checked"]]
    evidence_rows = [r for r in subset if r["is_risk"] == 1]

    return {
        "n": len(subset),
        "json_valid_rate": round(float(np.mean([r["json_valid"] for r in subset])), 4),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "type_exact": round(float(np.mean(type_hits)), 4),
        "type_acc_on_risk": round(
            float(np.mean([int(r["risk_type"] == r["gold_type"]) for r in risk_rows])), 4
        ) if risk_rows else None,
        "ref_valid_rate": round(
            float(np.mean([int(len(r["valid_law_refs"]) == len(r["law_refs"])) for r in refs_rows])), 4
        ) if refs_rows else None,
        "evidence_hit_rate": round(
            float(np.mean([r["evidence_hit"] for r in evidence_rows])), 4
        ) if evidence_rows else None,
        "avg_latency_s": round(float(np.mean([r["latency_s"] for r in subset])), 2),
        "gold_type_in_candidates": round(
            float(np.mean([bool(r["gold_in_candidates"]) for r in risk_rows if r.get("gold_in_candidates") is not None])), 4
        ) if any(r.get("gold_in_candidates") is not None for r in risk_rows) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--provider", default="deepseek", choices=["deepseek", "mimo", "qwen"])
    parser.add_argument("--retriever", default="dense", choices=["dense", "hybrid", "hybrid_rerank"])
    parser.add_argument("--type-top-n", type=int, default=0, help="候选风险类型数，0 表示全部 49 类")
    parser.add_argument("--type-driven", action="store_true", help="类型驱动检索：先选类型再按其 law_refs 取法条")
    parser.add_argument("--tag", default="", help="输出文件后缀，默认取 provider")
    args = parser.parse_args()

    tag = args.tag or args.provider
    cfg = config(args.provider)
    print(
        f"provider={cfg['provider']} model={cfg['model']} retriever={args.retriever} "
        f"type_top_n={args.type_top_n} type_driven={args.type_driven}",
        flush=True,
    )

    rows = load_eval_rows()
    if args.limit:
        rows = rows[: args.limit]
    print(f"eval rows={len(rows)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configs = [("type_driven", None)] if args.type_driven else [("no_rag", None), ("rag_k3", 3), ("rag_k5", 5)]
    report: dict = {
        "eval_rows": len(rows),
        "provider": cfg["provider"],
        "model": cfg["model"],
        "retriever": args.retriever,
        "type_top_n": args.type_top_n,
        "type_driven": args.type_driven,
        "configs": {},
    }

    for name, top_k in configs:
        print(f"\n=== {name} ===", flush=True)
        results = run(
            rows, top_k, args.workers, log_prefix=f"[{name}] ",
            provider=args.provider, retriever_mode=args.retriever,
            type_top_n=args.type_top_n,
            type_driven=args.type_driven,
        )
        out_path = OUT_DIR / f"l3_pred_{tag}_{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        report["configs"][name] = {
            "top_k": top_k,
            "overall": summarize(results),
            "train": summarize(results, "train"),
            "dev": summarize(results, "dev"),
            "test": summarize(results, "test"),
        }
        o = report["configs"][name]["overall"]
        print(
            f"{name}: F1 {o['f1']} P {o['precision']} R {o['recall']} "
            f"type {o['type_exact']} json {o['json_valid_rate']} "
            f"ref {o['ref_valid_rate']} ev {o['evidence_hit_rate']} {o['avg_latency_s']}s",
            flush=True,
        )

    with open(OUT_DIR / f"l3_baselines_report_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== L3 基线对比（全量 {len(rows)} 条真实条款，{cfg['model']}）===", flush=True)
    print(f"{'config':10s} {'F1':>6s} {'P':>6s} {'R':>6s} {'type':>6s} {'json':>6s} {'ref':>6s} {'ev':>6s} {'lat':>6s}", flush=True)
    for name, _ in configs:
        o = report["configs"][name]["overall"]
        fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
        print(
            f"{name:10s} {o['f1']:.3f} {o['precision']:.3f} {o['recall']:.3f} "
            f"{o['type_exact']:.3f} {o['json_valid_rate']:.3f} "
            f"{fmt(o['ref_valid_rate'])} {fmt(o['evidence_hit_rate'])} {o['avg_latency_s']:5.1f}s",
            flush=True,
        )
    print(f"\nreport -> {OUT_DIR / f'l3_baselines_report_{tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
