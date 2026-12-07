"""端到端入口：合同原文 → L1 条款分 → L3_local 报告 → L4 规则审计 → 最终 JSON。

与分步执行的区别只是把三层串起来，并输出「报告 + 审计结论」合一的可交付文件。

用法：
  python L4_verify/run_nfec.py --contract-id Contract_00168
  python L4_verify/run_nfec.py --split test --limit 5 --tag demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_local"))
sys.path.insert(0, str(ROOT / "L4_verify"))
from pipeline import L1Scorer, LawBook, load_contracts, load_taxonomy, predict_contract  # noqa: E402
from verify_nfec import load_corpus, load_type_index, verify_report  # noqa: E402

OUT_DIR = ROOT / "L4_verify" / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-id", default="")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--law-k", type=int, default=5)
    parser.add_argument("--type-rel", type=float, default=0.35)
    parser.add_argument("--tag", default="demo")
    args = parser.parse_args()

    contracts = load_contracts()
    if args.contract_id:
        targets = [contracts[args.contract_id]]
    else:
        targets = [c for c in contracts.values() if c["split"] == args.split]
        if args.limit:
            targets = targets[: args.limit]
    if not targets:
        raise SystemExit("没有匹配的合同")

    types, decision = load_taxonomy()
    scorer = L1Scorer(args.weights)
    book = LawBook(args.law_k)
    book.bind_types(types)
    type_index = load_type_index()
    corpus = set(load_corpus())

    out_dir = OUT_DIR / f"e2e_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"weights": args.weights, "contracts": [], "audit": {"pass": 0, "warn": 0, "fail": 0}}
    for contract in targets:
        report = predict_contract(contract, scorer, book, types, decision, args.top_k, args.type_rel)
        audit = verify_report(report, contract, type_index, corpus)
        summary["audit"][audit["status"]] += 1
        summary["contracts"].append({
            "contract_id": contract["contract_id"],
            "gold_level": contract["risk_level"],
            "pred_level": report["prediction"]["risk_level"],
            "pred_score": report["prediction"]["risk_score"],
            "pred_types": [t["name"] for t in report["risk_types"]],
            "audit": audit["status"],
        })
        final = {
            "contract": {"contract_id": contract["contract_id"], "title": contract.get("title", ""),
                         "category": contract.get("category", ""), "split": contract["split"]},
            "prediction": report["prediction"],
            "risk_types": report["risk_types"],
            "risk_clauses": report["risk_clauses"],
            "audit": audit,
            "meta": report["meta"],
        }
        (out_dir / f"{contract['contract_id']}.json").write_text(
            json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{contract['contract_id']} -> {report['prediction']['risk_level']} "
              f"audit={audit['status']} types={[t['name'] for t in report['risk_types']]}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成 {len(targets)} 份，审计分布 {summary['audit']}，输出目录 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
