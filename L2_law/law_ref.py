"""法条引用解析与匹配：把语料行与引用串统一成 (法名, 类型, 序号, 分项)。

语料行有两种形态：
  《劳动合同法》第三十九条 正文            → kind=art,    num=39
  《关于确立劳动关系有关事项的通知》一、（二）正文 → kind=policy, num=1, item=2
引用串沿用同一写法，允许法名简写（如《指导意见》），匹配时用法名互相包含判断。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_index import cn2int, int2cn  # noqa: E402

NAME_RE = re.compile(r"^《([^》]+)》")
LAW_NAME_RE = re.compile(r"《([^》]+)》")
ARTICLE_RE = re.compile(r"第\s*([一二三四五六七八九十百千零〇0-9]+)\s*条")
POLICY_RE = re.compile(r"^([一二三四五六七八九十]+)、\s*(?:（([一二三四五六七八九十]+)）)?")


def parse_chunk(line: str) -> dict | None:
    """解析语料行，返回 {law, kind, num, item}。"""
    m = NAME_RE.match(line)
    if not m:
        return None
    law, rest = m.group(1), line[m.end():].strip()
    mp = POLICY_RE.match(rest)
    if mp:
        return {"law": law, "kind": "policy", "num": cn2int(mp.group(1)),
                "item": cn2int(mp.group(2)) if mp.group(2) else None}
    ma = ARTICLE_RE.match(rest)
    if ma:
        return {"law": law, "kind": "art", "num": cn2int(ma.group(1)), "item": None}
    return None


def parse_ref(ref: str) -> dict | None:
    """解析引用串，法名缺省视为《劳动合同法》。"""
    m = LAW_NAME_RE.search(ref)
    law = m.group(1) if m else "劳动合同法"
    rest = ref[m.end():] if m else ref
    ma = ARTICLE_RE.search(rest)
    if ma:
        return {"law": law, "kind": "art", "num": cn2int(ma.group(1)), "item": None}
    mp = POLICY_RE.match(rest.strip())
    if mp:
        return {"law": law, "kind": "policy", "num": cn2int(mp.group(1)),
                "item": cn2int(mp.group(2)) if mp.group(2) else None}
    return None


def to_ref(line: str) -> str:
    """把语料行转成可读引用串。"""
    p = parse_chunk(line)
    if not p:
        return line[:40]
    if p["kind"] == "art":
        return f"《{p['law']}》第{int2cn(p['num'])}条"
    if p["item"] is None:
        return f"《{p['law']}》{int2cn(p['num'])}、"
    return f"《{p['law']}》{int2cn(p['num'])}、（{int2cn(p['item'])}）"


def ref_matches_chunk(ref: str, line: str) -> bool:
    """引用是否指向该语料行；法名允许简写，part 引用（不带分项）可匹配任一分项。"""
    a, b = parse_ref(ref), parse_chunk(line)
    if not a or not b:
        return False
    if not (a["law"] in b["law"] or b["law"] in a["law"]):
        return False
    if a["kind"] != b["kind"] or a["num"] != b["num"]:
        return False
    return a["item"] is None or a["item"] == b["item"]
