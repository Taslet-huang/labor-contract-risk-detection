"""Step 2: 主力模型批量标注（支持断点续跑与并发）。

输入 : data/sampled/sampled.jsonl
输出 : data/annotated/annotated.jsonl
用法 : python src/s2_annotate.py --limit 50
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from common import (
    ANNOTATED_DIR,
    SAMPLED_DIR,
    append_jsonl,
    ensure_dirs,
    load_prompt,
    load_taxonomy,
    read_jsonl,
    risk_index,
    taxonomy_text,
    write_jsonl,
)
from llm_client import chat, make_client, parse_json, resolve_provider


def build_system_prompt() -> str:
    taxonomy = load_taxonomy()
    return load_prompt("annotate_clause.md").replace("{{TAXONOMY}}", taxonomy_text(taxonomy))


def normalize(row: dict, obj: dict, index: dict[str, dict], provider: dict) -> dict:
    risk_type = str(obj.get("risk_type") or "NONE").strip().upper()
    is_risk = obj.get("is_risk")
    if is_risk is None:
        is_risk = risk_type != "NONE"
    is_risk = bool(is_risk)

    level = str(obj.get("risk_level") or "").strip().lower()
    category = str(obj.get("category") or "").strip().upper()
    valid = True

    if is_risk:
        if risk_type not in index:
            valid = False
            level = level or "medium"
        else:
            level = index[risk_type]["level"]
            category = index[risk_type]["category"]
    else:
        risk_type, level, category = "NONE", "none", ""

    law_refs = obj.get("law_refs") or []
    if not isinstance(law_refs, list):
        law_refs = [str(law_refs)]
    secondary = obj.get("secondary") or []
    if not isinstance(secondary, list):
        secondary = [str(secondary)]

    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    evidence = str(obj.get("evidence") or "").strip()
    if evidence and evidence not in row["text"]:
        # 证据必须来自原文，模型改写时置空并标记，交由人工复核
        evidence = ""
        valid = False

    return {
        **row,
        "risk_type": risk_type,
        "risk_level": level,
        "category": category,
        "is_risk": is_risk,
        "label": int(is_risk),
        "secondary": secondary,
        "evidence": evidence,
        "law_refs": law_refs,
        "reason": str(obj.get("reason") or "").strip(),
        "confidence": confidence,
        "valid": valid,
        "provider": provider["name"],
        "model": provider["model"],
        "annotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_response": obj,
    }


def annotate_one(row: dict, client, provider: dict, system_prompt: str, index: dict) -> dict:
    user = (
        f"【合同元信息】行业：{row.get('industry', '未知')}；"
        f"合同类型：{row.get('contract_type', '未知')}\n"
        f"【条款原文】\n{row['text']}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]
    for attempt in range(2):
        content = chat(client, provider, messages)
        try:
            obj = parse_json(content)
            return normalize(row, obj, index, provider)
        except Exception as exc:  # noqa: BLE001
            if attempt == 1:
                return {
                    **row,
                    "risk_type": "NONE",
                    "risk_level": "none",
                    "category": "",
                    "is_risk": False,
                    "label": 0,
                    "secondary": [],
                    "evidence": "",
                    "law_refs": [],
                    "reason": f"解析失败: {exc}",
                    "confidence": 0.0,
                    "valid": False,
                    "provider": provider["name"],
                    "model": provider["model"],
                    "annotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "raw_response": {"_raw_text": content[:1000]},
                }
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {"role": "user", "content": "上面的输出不是合法 JSON，请只输出一个 JSON 对象。"}
            )
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM 批量标注")
    parser.add_argument("--input", type=Path, default=SAMPLED_DIR / "sampled.jsonl")
    parser.add_argument("--output", type=Path, default=ANNOTATED_DIR / "annotated.jsonl")
    parser.add_argument("--provider", default="annotator", help="config/pipeline.yaml 中的角色名或厂商名")
    parser.add_argument("--limit", type=int, default=0, help="最多标注多少条，0 表示全部")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="清空已有结果重新标注")
    args = parser.parse_args()

    ensure_dirs()
    rows = read_jsonl(args.input)
    if not rows:
        raise SystemExit(f"输入为空: {args.input}，请先运行 s1_build_pool.py")
    rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    if args.overwrite and args.output.exists():
        args.output.unlink()
    existing = read_jsonl(args.output)
    invalid = [r for r in existing if not r.get("valid")]
    existing = [r for r in existing if r.get("valid")]
    if invalid:
        write_jsonl(args.output, existing)
        print(f"发现 {len(invalid)} 条无效标注，已清理并将在本轮重试")
    done_ids = {r["clause_id"] for r in existing}
    todo = [r for r in rows if r["clause_id"] not in done_ids]
    if not todo:
        print("没有需要新标注的条款。")
        write_jsonl(args.output, sorted(existing, key=lambda r: r["clause_id"]))
        return

    provider, cfg = resolve_provider(args.provider)
    client = make_client(provider, cfg)
    system_prompt = build_system_prompt()
    index = risk_index(load_taxonomy())
    workers = cfg.get("pipeline", {}).get("annotate_concurrency", 4)
    print(f"使用 {provider['name']} / {provider['model']} 标注 {len(todo)} 条，并发 {workers}")

    results = list(existing)
    failed = 0
    start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(annotate_one, row, client, provider, system_prompt, index): row
            for row in todo
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
                results.append(row)
                # 逐条落盘，长时间任务中断后可直接续跑
                append_jsonl(args.output, row)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[失败] {futures[future]['clause_id']}: {exc}")
            if i % 10 == 0 or i == len(todo):
                print(f"进度 {i}/{len(todo)}，耗时 {time.time() - start:.0f}s")

    write_jsonl(args.output, sorted(results, key=lambda r: r["clause_id"]))
    valid = sum(1 for r in results if r.get("valid"))
    risky = sum(1 for r in results if r.get("is_risk"))
    print(f"完成：有效 {valid}/{len(results)}，判为风险 {risky} 条，失败 {failed} 条")
    print(f"输出: {args.output}")


if __name__ == "__main__":
    main()
