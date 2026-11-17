"""Step 4: 生成式数据增强（关键词组合 → 合成合同文本）。

对应论文 1 的第 3 步：用关键词组合生成无结构合同文本，补充长尾风险与合规负样本。
生成数据只用于训练增强，不得进入测试集。

输入 : config/taxonomy.yaml
输出 : data/augmented/augmented.jsonl
用法 : python src/s4_augment.py --per-risk 2 --negatives 20
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from common import (
    AUGMENTED_DIR,
    append_jsonl,
    ensure_dirs,
    load_config,
    load_prompt,
    load_taxonomy,
    read_jsonl,
    risk_index,
    value_counts,
    write_json,
    write_jsonl,
)
from llm_client import chat, make_client, parse_json, resolve_provider

INDUSTRIES = [
    "互联网",
    "制造业",
    "餐饮服务",
    "教育培训",
    "医疗护理",
    "物流运输",
    "建筑施工",
    "零售商贸",
    "金融理财",
    "管理咨询",
    "电子商务",
    "酒店住宿",
]

CONTRACT_TYPES = [
    "固定期限一年",
    "固定期限两年",
    "固定期限三年",
    "无固定期限",
    "以完成一定工作任务为期限",
]


def build_jobs(per_risk: int, negatives: int, seed: int) -> list[dict]:
    taxonomy = load_taxonomy()
    risk_types = [rt for cat in taxonomy["categories"] for rt in cat["risk_types"]]
    jobs = [
        {"risk_type": rt["id"], "risk_name": rt["name"], "criteria": rt["criteria"]}
        for rt in risk_types
        for _ in range(per_risk)
    ]
    jobs += [
        {"risk_type": "NONE", "risk_name": "无风险", "criteria": "全部条款合法合规"}
        for _ in range(negatives)
    ]
    rng = random.Random(seed)
    rng.shuffle(jobs)
    for i, job in enumerate(jobs):
        job["industry"] = INDUSTRIES[i % len(INDUSTRIES)]
        job["contract_type"] = CONTRACT_TYPES[(i // len(INDUSTRIES)) % len(CONTRACT_TYPES)]
        job["clause_count"] = 9 + i % 4
        job["doc_id"] = f"aug_{i + 1:05d}"
    return jobs


def generate_one(job: dict, client, provider: dict, template: str, index: dict) -> dict:
    prompt = (
        template.replace("{{INDUSTRY}}", job["industry"])
        .replace("{{CONTRACT_TYPE}}", job["contract_type"])
        .replace("{{RISK_TYPE}}", f"{job['risk_type']} {job['risk_name']}")
        .replace("{{RISK_CRITERIA}}", job["criteria"])
        .replace("{{CLAUSE_COUNT}}", str(job["clause_count"]))
    )
    content = chat(
        client,
        provider,
        [{"role": "system", "content": prompt}],
        max_tokens=3000,
    )
    obj = parse_json(content)
    clauses = obj.get("clauses") or []
    doc_id = job["doc_id"]
    rows: list[dict] = []
    planted_found = 0
    for j, clause in enumerate(clauses):
        text = str(clause.get("text") or "").strip()
        if len(text) < 8:
            continue
        risk_type = str(clause.get("risk_type") or "NONE").strip().upper()
        if risk_type not in index and risk_type != "NONE":
            risk_type = "NONE"
        planted = bool(clause.get("planted"))
        if planted and risk_type == job["risk_type"]:
            planted_found += 1
        rows.append(
            {
                "clause_id": f"{doc_id}-C{j:03d}",
                "doc_id": doc_id,
                "text": text,
                "risk_type": risk_type,
                "risk_level": index[risk_type]["level"] if risk_type in index else "none",
                "category": index[risk_type]["category"] if risk_type in index else "",
                "is_risk": risk_type != "NONE",
                "label": int(risk_type != "NONE"),
                "source": "llm_augmented",
                "industry": job["industry"],
                "contract_type": job["contract_type"],
                "target_risk_type": job["risk_type"],
                "planted": planted,
                "valid": True,
                "generator": provider["name"],
                "model": provider["model"],
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
    return {
        "doc_id": doc_id,
        "target_risk_type": job["risk_type"],
        "rows": rows,
        "planted_found": planted_found,
        "empty": not rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM 生成式数据增强")
    parser.add_argument("--per-risk", type=int, default=2, help="每个风险类型生成几份合同")
    parser.add_argument("--negatives", type=int, default=20, help="额外生成几份全合规合同")
    parser.add_argument("--limit-docs", type=int, default=0, help="调试用：只生成前 N 份")
    parser.add_argument("--overwrite", action="store_true", help="清空已有增强结果重新生成")
    parser.add_argument("--provider", default="generator")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    provider, cfg = resolve_provider(args.provider)
    client = make_client(provider, cfg)
    taxonomy = load_taxonomy()
    index = risk_index(taxonomy)
    template = load_prompt("generate_contract.md")
    output = AUGMENTED_DIR / "augmented.jsonl"
    if args.overwrite and output.exists():
        output.unlink()

    jobs = build_jobs(args.per_risk, args.negatives, cfg.get("pipeline", {}).get("random_seed", 42))
    if args.limit_docs:
        jobs = jobs[: args.limit_docs]
    existing = read_jsonl(output)
    done_docs = {r["doc_id"] for r in existing}
    jobs = [job for job in jobs if job["doc_id"] not in done_docs]
    print(
        f"使用 {provider['name']} / {provider['model']} 生成 {len(jobs)} 份合成合同"
        f"（已有 {len(done_docs)} 份，自动跳过）"
    )

    all_rows: list[dict] = list(existing)
    planted_missing = 0
    failed = 0
    start = time.time()
    workers = cfg.get("pipeline", {}).get("annotate_concurrency", 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(generate_one, job, client, provider, template, index): job
            for job in jobs
        }
        for i, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
                # 逐份落盘，中断后重跑可按 doc_id 跳过
                for row in result["rows"]:
                    append_jsonl(output, row)
                all_rows.extend(result["rows"])
                if job["risk_type"] != "NONE" and result["planted_found"] == 0:
                    planted_missing += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[失败] 目标风险 {job['risk_type']}: {exc}")
            if i % 10 == 0 or i == len(jobs):
                print(f"进度 {i}/{len(jobs)}，累计条款 {len(all_rows)}，耗时 {time.time() - start:.0f}s")

    write_jsonl(output, sorted(all_rows, key=lambda r: r["clause_id"]))
    stats = {
        "docs": len({r["doc_id"] for r in all_rows}),
        "clauses": len(all_rows),
        "risk_clauses": sum(r["is_risk"] for r in all_rows),
        "planted_missing_docs": planted_missing,
        "failed_docs": failed,
        "risk_type_distribution": value_counts(all_rows, "risk_type"),
        "industry_distribution": value_counts(all_rows, "industry"),
        "source_distribution": dict(Counter(r["source"] for r in all_rows)),
    }
    write_json(AUGMENTED_DIR / "augment_stats.json", stats)
    print(
        f"完成：{stats['docs']} 份合同 / {stats['clauses']} 条条款，"
        f"其中风险条款 {stats['risk_clauses']} 条，失败 {failed} 份"
    )
    if planted_missing:
        print(f"注意：{planted_missing} 份合同未生成目标风险条款，建议抽查提示词效果")
    print(f"输出: {AUGMENTED_DIR / 'augmented.jsonl'}")


if __name__ == "__main__":
    main()
