"""Step 3: 交叉复核（第二个厂商模型独立重判，降低单模型偏差）。

输入 : data/annotated/annotated.jsonl
输出 : data/annotated/verified.jsonl、disagreements.jsonl、verify_stats.json
用法 : python src/s3_cross_verify.py --sample 100
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import (
    ANNOTATED_DIR,
    cohen_kappa,
    ensure_dirs,
    load_config,
    load_prompt,
    load_taxonomy,
    read_jsonl,
    risk_index,
    taxonomy_text,
    write_json,
    write_jsonl,
)
from llm_client import chat, make_client, parse_json, resolve_provider


def verify_one(row: dict, client, provider: dict, system_prompt: str, index: dict) -> dict:
    user = (
        f"【合同元信息】行业：{row.get('industry', '未知')}；"
        f"合同类型：{row.get('contract_type', '未知')}\n"
        f"【条款原文】\n{row['text']}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]
    content = chat(client, provider, messages)
    obj = parse_json(content)

    risk_type = str(obj.get("risk_type") or "NONE").strip().upper()
    is_risk = obj.get("is_risk")
    if is_risk is None:
        is_risk = risk_type != "NONE"
    is_risk = bool(is_risk)
    if not is_risk:
        risk_type = "NONE"
    valid = risk_type == "NONE" or risk_type in index
    evidence = str(obj.get("evidence") or "").strip()
    if evidence and evidence not in row["text"]:
        evidence = ""
        valid = False
    try:
        confidence = max(0.0, min(1.0, float(obj.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "clause_id": row["clause_id"],
        "text": row["text"],
        "risk_type": risk_type,
        "risk_level": index[risk_type]["level"] if risk_type in index else ("none" if not is_risk else "medium"),
        "is_risk": is_risk,
        "evidence": evidence,
        "law_refs": obj.get("law_refs") or [],
        "reason": str(obj.get("reason") or "").strip(),
        "confidence": confidence,
        "valid": valid,
        "provider": provider["name"],
        "model": provider["model"],
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="第二模型交叉复核")
    parser.add_argument("--input", type=Path, default=ANNOTATED_DIR / "annotated.jsonl")
    parser.add_argument("--output", type=Path, default=ANNOTATED_DIR / "verified.jsonl")
    parser.add_argument("--sample", type=int, default=100, help="复核条数，0 表示全部")
    parser.add_argument("--provider", default="verifier")
    args = parser.parse_args()

    ensure_dirs()
    rows = [r for r in read_jsonl(args.input) if r.get("valid") and r.get("risk_type")]
    if not rows:
        raise SystemExit(f"没有可用标注结果: {args.input}，请先运行 s2_annotate.py")

    cfg = load_config()
    seed = cfg.get("pipeline", {}).get("random_seed", 42)
    if args.sample and args.sample < len(rows):
        rng = np.random.default_rng(seed)
        picked = rng.choice(len(rows), size=args.sample, replace=False)
        rows = [rows[i] for i in sorted(picked)]

    provider, cfg = resolve_provider(args.provider)
    client = make_client(provider, cfg)
    taxonomy = load_taxonomy()
    system_prompt = load_prompt("verify_clause.md").replace("{{TAXONOMY}}", taxonomy_text(taxonomy))
    index = risk_index(taxonomy)
    workers = cfg.get("pipeline", {}).get("annotate_concurrency", 4)

    print(f"使用 {provider['name']} / {provider['model']} 复核 {len(rows)} 条")
    verified: list[dict] = []
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(verify_one, row, client, provider, system_prompt, index): row
            for row in rows
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                verified.append(future.result())
            except Exception as exc:  # noqa: BLE001
                print(f"[失败] {futures[future]['clause_id']}: {exc}")
            if i % 10 == 0 or i == len(rows):
                print(f"进度 {i}/{len(rows)}，耗时 {time.time() - start:.0f}s")

    by_id = {r["clause_id"]: r for r in rows}
    for item in verified:
        source = by_id[item["clause_id"]]
        item["annotator_risk_type"] = source["risk_type"]
        item["annotator_risk_level"] = source["risk_level"]
        item["annotator_confidence"] = source.get("confidence", 0.0)

    primary = [r["annotator_risk_type"] for r in verified]
    secondary = [r["risk_type"] for r in verified]
    binary_a = [r["annotator_risk_level"] != "none" for r in verified]
    binary_b = [r["is_risk"] for r in verified]

    stats = {
        "n": len(verified),
        "exact_type_agreement": round(sum(a == b for a, b in zip(primary, secondary)) / max(1, len(verified)), 4),
        "binary_agreement": round(sum(a == b for a, b in zip(binary_a, binary_b)) / max(1, len(verified)), 4),
        "cohen_kappa_type": round(cohen_kappa(primary, secondary), 4),
        "cohen_kappa_binary": round(cohen_kappa(binary_a, binary_b), 4),
        "annotator_risk_rate": round(sum(binary_a) / max(1, len(binary_a)), 4),
        "verifier_risk_rate": round(sum(binary_b) / max(1, len(binary_b)), 4),
        "disagreement_pairs": dict(
            Counter(f"{a}->{b}" for a, b in zip(primary, secondary) if a != b).most_common(15)
        ),
    }
    disagreements = [
        {**item, "pair": f"{item['annotator_risk_type']}->{item['risk_type']}"}
        for item in verified
        if item["annotator_risk_type"] != item["risk_type"]
    ]

    write_jsonl(args.output, verified)
    write_jsonl(ANNOTATED_DIR / "disagreements.jsonl", disagreements)
    write_json(ANNOTATED_DIR / "verify_stats.json", stats)

    print(
        f"一致率：类型 {stats['exact_type_agreement']:.2%}，"
        f"二分类 {stats['binary_agreement']:.2%}；"
        f"Kappa(type)={stats['cohen_kappa_type']:.3f}，Kappa(binary)={stats['cohen_kappa_binary']:.3f}"
    )
    print(f"输出: {args.output}，不一致 {len(disagreements)} 条 → disagreements.jsonl")


if __name__ == "__main__":
    main()
