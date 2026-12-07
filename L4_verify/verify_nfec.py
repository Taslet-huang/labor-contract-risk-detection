"""L4 本地校验（NFEC 版）：对 L3_local 的报告做规则审计，不加载任何外部模型。

四层检查：
  1. 证据一致性（硬拦截）：风险条款原文必须是合同 full_text 的连续子串；
  2. 引用来源（硬拦截）：引用的法条必须存在于 L2 语料，且与报告附带的法条正文一致；
  3. 要素-引用一致（警告）：引用应落在该条款所属要素的 law_refs 内；
  4. 报告完整性（警告）：非「无风险」结论必须给出至少一个风险要素与一条风险条款。

设计口径与旧 L4 一致：只硬拦截「证据/引用造假」，语义判断只记警告，避免误杀金标。

用法：
  python L4_verify/verify_nfec.py --reports L3_local/outputs/reports --tag eval
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L2_law"))
from law_ref import parse_chunk, ref_matches_chunk, to_ref  # noqa: E402

DATA_DIR = ROOT / "data" / "nfec"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "nfec_taxonomy.yaml"
LAW_CHUNKS = ROOT / "law_chunks.txt"
OUT_DIR = ROOT / "L4_verify" / "outputs"


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def load_corpus() -> list[str]:
    return [line for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_type_index() -> dict[str, dict]:
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    return {rt["name"]: rt for cat in tax["categories"] for rt in cat["risk_types"]}


def load_contracts() -> dict[str, dict]:
    path = DATA_DIR / "contracts.jsonl"
    return {c["contract_id"]: c for c in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def verify_report(report: dict, contract: dict, type_index: dict[str, dict], corpus: list[str]) -> dict:
    full = norm(contract["full_text"])
    types = {t["name"] for t in report.get("risk_types", [])}
    clause_checks = []
    n_cite, n_cite_ok, n_scope_ok = 0, 0, 0

    for clause in report.get("risk_clauses", []):
        issues: list[str] = []
        if norm(clause["text"]) not in full:
            issues.append("证据不在合同中")
        for law in clause.get("laws", []):
            n_cite += 1
            parsed = parse_chunk(law.get("text", ""))
            if not parsed or to_ref(law["text"]) != law.get("ref"):
                issues.append(f"引用无法解析:{law.get('ref')}")
                continue
            if law["text"] not in corpus:
                issues.append(f"引用不在语料:{law.get('ref')}")
                continue
            n_cite_ok += 1
            scoped = [r for t in types for r in type_index.get(t, {}).get("law_refs", [])]
            if scoped and not any(ref_matches_chunk(r, law["text"]) for r in scoped):
                issues.append(f"引用与要素不符:{law.get('ref')}")
            else:
                n_scope_ok += 1
        clause_checks.append({
            "clause_no": clause["clause_no"],
            "status": "fail" if any(x.startswith(("证据", "引用无法", "引用不在")) for x in issues)
            else ("warn" if issues else "pass"),
            "issues": issues,
        })

    global_issues: list[str] = []
    if report["prediction"]["risk_level"] != "无风险":
        if not types:
            global_issues.append("有风险结论但缺少风险要素")
        if not report.get("risk_clauses"):
            global_issues.append("有风险结论但缺少风险条款")

    failed = [c for c in clause_checks if c["status"] == "fail"]
    return {
        "contract_id": report["contract_id"],
        "gold_level": contract.get("risk_level"),
        "pred_level": report["prediction"]["risk_level"],
        "pred_score": report["prediction"]["risk_score"],
        "pred_types": sorted(types),
        "status": "fail" if failed or global_issues else
                  ("warn" if any(c["issues"] for c in clause_checks) else "pass"),
        "global_issues": global_issues,
        "clauses": clause_checks,
        "citations": {"n": n_cite, "valid": n_cite_ok, "in_scope": n_scope_ok},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", default=str(ROOT / "L3_local" / "outputs" / "reports"))
    parser.add_argument("--tag", default="eval")
    args = parser.parse_args()

    report_dir = Path(args.reports)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    contracts = load_contracts()
    type_index = load_type_index()
    corpus = load_corpus()
    corpus_set = set(corpus)

    results = []
    for path in sorted(report_dir.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        contract = contracts.get(report["contract_id"])
        if not contract:
            continue
        results.append(verify_report(report, contract, type_index, corpus_set))

    n_cite = sum(r["citations"]["n"] for r in results)
    summary = {
        "reports": len(results),
        "status": {s: sum(1 for r in results if r["status"] == s) for s in ("pass", "warn", "fail")},
        "citations": n_cite,
        "citation_valid_rate": round(sum(r["citations"]["valid"] for r in results) / n_cite, 4) if n_cite else 0.0,
        "citation_in_scope_rate": round(sum(r["citations"]["in_scope"] for r in results) / n_cite, 4) if n_cite else 0.0,
        "results": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"l4_nfec_{args.tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("reports", "status", "citations",
                                              "citation_valid_rate", "citation_in_scope_rate")},
                     ensure_ascii=False, indent=2), flush=True)
    print("写入", out, flush=True)


if __name__ == "__main__":
    main()
