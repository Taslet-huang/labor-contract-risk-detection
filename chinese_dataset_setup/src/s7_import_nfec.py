"""S7：导入 NFEC-Risk 新业态合同数据集，产出统一契约的条款级数据。

源数据：data/external/nfec_risk_contracts.jsonl（1,500 份合同）
  - toxic_clause_ids 有三种写法：`第8条` / `风险条款1` / `Contract_xxx_E03069`，
    其中后两种是「第 N 条致险条款」的序号而不是条款编号，不能直接当条号用；
  - toxic_clause_texts 是致险条款原文，多条之间以 ` ||| ` 分隔。
  因此本脚本**以文本对齐为准**（实测 1,220 条致险文本全部可对齐），
  仅在文本缺失时回退到 `第N条` 解析，避免把错误条款标成正例。

输出（data/nfec/）：
  contracts.jsonl        合同级：contract_id/split/risk_level/risk_types/full_text
  clauses_{train,dev,test}.jsonl
                         条款级：clause_id/doc_id/clause_no/text/label/risk_types
                         label: 1=致险条款, 0=无风险合同的条款, -1=风险合同中未被标注的条款
  stats.json             规模、标签分布、合同级三档分布、文本对齐情况

用法：
  python chinese_dataset_setup/src/s7_import_nfec.py
  python chinese_dataset_setup/src/s7_import_nfec.py --check   # 只打印统计，不写文件
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "external" / "nfec_risk_contracts.jsonl"
SRC_FALLBACK = ROOT / "nfec_risk_contracts.jsonl"
OUT_DIR = ROOT / "data" / "nfec"

CLAUSE_RE = re.compile(r"^\s*(\d+)\s*[.、．]\s*")
ARTICLE_REF_RE = re.compile(r"第\s*(\d+)\s*条")
PUNCT_RE = re.compile(r"[\s，。；：、（）()“”\"'‘’！？!?·.,;:—\-]")


def norm(text: str) -> str:
    """去掉空白与标点，仅用于致险文本与条款原文的对齐。"""
    return PUNCT_RE.sub("", text or "")


def split_clauses(text: str, min_len: int = 8) -> dict[int, str]:
    """按行首数字编号切分条款；【章节标题】不单独成条。"""
    clauses: dict[int, str] = {}
    cur: int | None = None
    buf: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = CLAUSE_RE.match(line)
        if m:
            if cur is not None:
                clauses[cur] = " ".join(buf).strip()
            cur, buf = int(m.group(1)), [line[m.end():].strip()]
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        clauses[cur] = " ".join(buf).strip()
    return {k: v for k, v in clauses.items() if len(v) >= min_len}


NO_RISK_ALIASES = {"无风险", "NONE", "None", "none", "无"}


def split_types(value: str) -> list[str]:
    """解析 8 类风险标签；无风险标记（如 `无风险`）不进入类型集合。"""
    items = [x.strip() for x in re.split(r"[|｜]", value or "") if x.strip()]
    return [x for x in items if x not in NO_RISK_ALIASES]


def align_toxic(clauses: dict[int, str], texts: list[str], ids: list[str]) -> tuple[list[int], str]:
    """把致险条款对齐到条号；返回 (条号列表, 对齐方式)。"""
    pool = {num: norm(t) for num, t in clauses.items()}
    matched: list[int] = []
    for text in texts:
        key = norm(text)
        if not key:
            continue
        hit = [num for num, body in pool.items() if key and (key in body or body in key)]
        if hit:
            # 多条命中时取文本最接近的（长度差最小）
            hit.sort(key=lambda n: abs(len(pool[n]) - len(key)))
            matched.append(hit[0])
    if matched:
        return sorted(set(matched)), "text"
    # 回退：只认明确的「第N条」，`风险条款N` 是序号，不能映射条号
    fallback: list[int] = []
    for cid in ids:
        m = ARTICLE_REF_RE.search(cid)
        if m and int(m.group(1)) in clauses:
            fallback.append(int(m.group(1)))
    return sorted(set(fallback)), ("id" if fallback else "none")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只统计不写文件")
    args = parser.parse_args()

    src = SRC if SRC.exists() else SRC_FALLBACK
    if not src.exists():
        raise SystemExit(f"未找到 NFEC 数据：{SRC}")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]

    contracts: list[dict] = []
    clauses: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    align_stat = Counter()
    type_stat = Counter()
    level_stat = Counter()
    label_stat = Counter()

    for row in rows:
        split = row.get("split")
        if split not in clauses:
            continue
        text = row.get("full_text") or ""
        parts = split_clauses(text)
        risk_types = split_types(row.get("risk_type_normalized"))
        level = row.get("document_risk_level") or ("高风险" if row.get("has_risk") else "无风险")
        level_stat[level] += 1
        for t in risk_types:
            type_stat[t] += 1

        toxic_texts = [x.strip() for x in (row.get("toxic_clause_texts") or "").split("|||") if x.strip()]
        toxic_ids = [x.strip() for x in (row.get("toxic_clause_ids") or "").split("|||") if x.strip()]
        if not toxic_ids:
            toxic_ids = [x.strip() for x in (row.get("toxic_clause_ids") or "").split("|") if x.strip()]
        if row.get("has_risk"):
            toxic_nos, how = align_toxic(parts, toxic_texts, toxic_ids)
            align_stat[how] += 1
        else:
            toxic_nos, how = [], "no_risk"

        contracts.append({
            "contract_id": row["contract_id"],
            "title": row.get("contract_title", ""),
            "category": row.get("contract_category", ""),
            "risk_level": level,
            "has_risk": bool(row.get("has_risk")),
            "risk_types": risk_types,
            "toxic_clause_nos": toxic_nos,
            "align": how,
            "total_clauses": len(parts),
            "quality_status": row.get("quality_status", ""),
            "split": split,
            "full_text": text,
        })

        for num, body in parts.items():
            if not row.get("has_risk"):
                label = 0
            elif num in toxic_nos:
                label = 1
            else:
                label = -1  # 风险合同中未被标注的条款：不作为负例
            label_stat[(split, label)] += 1
            clauses[split].append({
                "clause_id": f"{row['contract_id']}_c{num:02d}",
                "doc_id": row["contract_id"],
                "clause_no": num,
                "text": body,
                "label": label,
                "risk_types": risk_types if label >= 0 else [],
                "contract_level": level,
                "split": split,
                "origin": "nfec",
            })

    stats = {
        "source": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        "contracts": len(contracts),
        "contract_split": dict(Counter(c["split"] for c in contracts)),
        "risk_level": dict(level_stat),
        "risk_types": dict(type_stat.most_common()),
        "align": dict(align_stat),
        "clauses": {k: len(v) for k, v in clauses.items()},
        "labels": {f"{k[0]}:{k[1]}": v for k, v in sorted(label_stat.items())},
        "avg_clauses": round(sum(c["total_clauses"] for c in contracts) / max(len(contracts), 1), 2),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if args.check:
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "contracts.jsonl", "w", encoding="utf-8") as f:
        for c in contracts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    for split, items in clauses.items():
        with open(OUT_DIR / f"clauses_{split}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写入", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
