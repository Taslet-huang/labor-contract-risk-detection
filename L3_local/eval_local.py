"""L3 本地层的评测：在 NFEC 的 test/dev 合同上跑完整报告并统计四类指标。

指标口径：
  - 合同级三档：无风险/中风险/高风险，accuracy 与 macro-F1，主指标
  - 合同级二分类：有无风险 P/R/F1
  - 8 类要素：合同级多标签 micro/macro F1 与完全一致率
  - 致险条款定位：金标风险合同中 Top-1/Top-3 条款是否命中 toxic_clause_nos
  - 法条引用：总数、在语料内比例、落在要素 law_refs 内比例
  - Self-RAG（--self-rag）：检索门跳过量、纠正次数、未解决数、平均引用数

用法：
  python L3_local/eval_local.py --split test --tag base
  python L3_local/eval_local.py --split test --weights L1_zh/outputs/nfec_rag_lora --tag rag
  python L3_local/eval_local.py --split test --self-rag --tag selfrag
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_local"))
from pipeline import (L1Scorer, LawBook, RetrieveGate, SelfRAGCritic,  # noqa: E402
                      load_contracts, load_taxonomy, predict_contract)

OUT_DIR = ROOT / "L3_local" / "outputs"
LEVELS = ["无风险", "中风险", "高风险"]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def type_metrics(gold: list[set[str]], pred: list[set[str]], labels: list[str]) -> dict:
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    fp = sum(len(p - g) for g, p in zip(gold, pred))
    fn = sum(len(g - p) for g, p in zip(gold, pred))
    micro = prf(tp, fp, fn)
    per_type = {}
    for label in labels:
        t = sum(1 for g, p in zip(gold, pred) if label in g and label in p)
        f = sum(1 for g, p in zip(gold, pred) if label in p and label not in g)
        n = sum(1 for g, p in zip(gold, pred) if label in g and label not in p)
        per_type[label] = {**prf(t, f, n), "support": sum(1 for g in gold if label in g)}
    macro = round(sum(v["f1"] for v in per_type.values()) / len(labels), 4) if labels else 0.0
    exact = sum(1 for g, p in zip(gold, pred) if g == p) / max(len(gold), 1)
    return {"micro": micro, "macro_f1": macro, "exact_match": round(exact, 4), "per_type": per_type}


def level_metrics(gold: list[str], pred: list[str]) -> dict:
    cm = [[0] * 3 for _ in range(3)]
    for g, p in zip(gold, pred):
        cm[LEVELS.index(g)][LEVELS.index(p)] += 1
    f1s, per_class = [], {}
    for i, name in enumerate(LEVELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(3)) - tp
        fn = sum(cm[i]) - tp
        m = prf(tp, fp, fn)
        f1s.append(m["f1"])
        per_class[name] = {**m, "support": sum(cm[i])}
    acc = sum(cm[i][i] for i in range(3)) / max(sum(map(sum, cm)), 1)
    return {"accuracy": round(acc, 4), "macro_f1": round(sum(f1s) / 3, 4),
            "per_class": per_class, "confusion": cm}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--base-model", default="chinese-roberta-local")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--law-k", type=int, default=5)
    parser.add_argument("--type-rel", type=float, default=0.35)
    parser.add_argument("--sem-lambda", type=float, default=0.0)
    parser.add_argument("--sem-source", default="criteria", choices=["criteria", "law_refs"])
    parser.add_argument("--tag", default="base")
    parser.add_argument("--self-rag", action="store_true")
    parser.add_argument("--gate-score-min", type=float, default=0.30)
    parser.add_argument("--gate-kw-min", type=int, default=1)
    parser.add_argument("--gate-model", default="")
    parser.add_argument("--gate-thr", type=float, default=0.5)
    parser.add_argument("--sim-min", type=float, default=0.40)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--save-reports", action="store_true")
    args = parser.parse_args()

    contracts = [c for c in load_contracts().values() if c["split"] == args.split]
    if args.limit:
        contracts = contracts[: args.limit]
    if not contracts:
        raise SystemExit("没有匹配的合同")

    types, decision = load_taxonomy()
    labels = [t["name"] for t in types]
    scorer = L1Scorer(args.weights, args.base_model)
    book = LawBook(args.law_k)
    book.bind_types(types)
    gate = RetrieveGate(args.gate_score_min, args.gate_kw_min, thr=args.gate_thr,
                        types=types, model_path=args.gate_model or None) if args.self_rag else None
    critic = SelfRAGCritic(args.sim_min, args.max_rounds) if args.self_rag else None

    reports = [predict_contract(c, scorer, book, types, decision, args.top_k, args.type_rel,
                                gate, critic, args.sem_lambda, args.sem_source)
               for c in contracts]
    if args.save_reports:
        out_dir = OUT_DIR / f"reports_{args.tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for rep in reports:
            (out_dir / f"{rep['contract_id']}.json").write_text(
                json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    gold_level = [c["risk_level"] for c in contracts]
    pred_level = [r["prediction"]["risk_level"] for r in reports]
    gold_bin = [1 if x != "无风险" else 0 for x in gold_level]
    pred_bin = [1 if x != "无风险" else 0 for x in pred_level]
    tp = sum(1 for g, p in zip(gold_bin, pred_bin) if g == p == 1)
    fp = sum(1 for g, p in zip(gold_bin, pred_bin) if p == 1 and g == 0)
    fn = sum(1 for g, p in zip(gold_bin, pred_bin) if p == 0 and g == 1)

    gold_types = [set(c["risk_types"]) for c in contracts]
    pred_types = [{t["name"] for t in r["risk_types"]} for r in reports]

    hit1 = hit3 = loc_n = 0
    for c, r in zip(contracts, reports):
        gold = set(c["toxic_clause_nos"])
        if not gold:
            continue
        loc_n += 1
        ranked = [x["clause_no"] for x in r["risk_clauses"]]
        hit1 += 1 if ranked and ranked[0] in gold else 0
        hit3 += 1 if set(ranked[:3]) & gold else 0

    cites = [law for r in reports for c in r["risk_clauses"] for law in c["laws"]]
    sr = {"enabled": args.self_rag, "risk_clauses": sum(len(r["risk_clauses"]) for r in reports),
          "retrieval_calls": 0, "gated_skip": 0, "type_directed": 0, "dense": 0,
          "corrected": 0, "unresolved": 0, "weak_support": 0,
          "avg_citations": round(len(cites) / max(len(reports), 1), 4)}
    for r in reports:
        stats = r["meta"].get("self_rag", {}).get("stats", {})
        for k in ("retrieval_calls", "gated_skip", "type_directed", "dense",
                  "corrected", "unresolved", "weak_support"):
            sr[k] += stats.get(k, 0)
    if not args.self_rag:
        sr = {"enabled": False, "avg_citations": sr["avg_citations"]}
    summary = {
        "split": args.split,
        "n_contracts": len(contracts),
        "config": {"weights": args.weights, "top_k": args.top_k, "law_k": args.law_k,
                   "type_rel": args.type_rel, "rag": True, "self_rag": args.self_rag,
                   "sem_lambda": args.sem_lambda, "sem_source": args.sem_source,
                   "gate_score_min": args.gate_score_min if args.self_rag else None,
                   "gate_kw_min": args.gate_kw_min if args.self_rag else None,
                   "sim_min": args.sim_min if args.self_rag else None,
                   "max_rounds": args.max_rounds if args.self_rag else None},
        "level3": level_metrics(gold_level, pred_level),
        "binary": {**prf(tp, fp, fn), "n": len(gold_bin)},
        "types": type_metrics(gold_types, pred_types, labels),
        "localization": {"hit@1": round(hit1 / loc_n, 4) if loc_n else 0.0,
                         "hit@3": round(hit3 / loc_n, 4) if loc_n else 0.0, "n": loc_n},
        "citations": {"n": len(cites),
                      "in_scope": round(sum(1 for x in cites if x.get("in_scope")) / len(cites), 4)
                      if cites else 0.0},
        "self_rag": sr,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"eval_local_{args.tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_contracts", "level3", "binary", "localization",
                                              "citations", "self_rag")},
                     ensure_ascii=False, indent=2), flush=True)
    print("types micro/macro/exact:", summary["types"]["micro"], summary["types"]["macro_f1"],
          summary["types"]["exact_match"], flush=True)
    print("写入", out, flush=True)


if __name__ == "__main__":
    main()
