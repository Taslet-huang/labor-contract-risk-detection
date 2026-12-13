"""用户合同文本预处理：把「第X条 / 段落 / 长句」统一成 L3 可切分的编号条款格式。

L3 的 `split_clauses` 只认行首的阿拉伯数字编号（`1.` / `1、`），而用户粘贴或
OCR 得到的合同常见三种写法：`第一条`、纯段落、整段不带换行。这里统一转换，
转换后再交给 L3，避免出现「零条款 → 判无风险」的假阴性。
"""

from __future__ import annotations

import re

# 与 chinese_dataset_setup/src/s7_import_nfec.py 的 CLAUSE_RE 保持一致
CLAUSE_RE = re.compile(r"^\s*(\d+)\s*[.、．]\s*")
ARTICLE_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十百零〇两\d]+)\s*条\s*[　 \t:：、.．]?\s*")
SENT_RE = re.compile(r"(?<=[。；！？])")
MAX_TEXT = 30000

CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn2int(token: str) -> int | None:
    """中文数字转整数（支持 十三 / 一百零三 / 25）。无法解析返回 None。"""
    if token.isdigit():
        return int(token)
    section = num = 0
    for ch in token:
        if ch in CN_DIGITS:
            num = CN_DIGITS[ch]
        elif ch in CN_UNITS:
            section += (num or 1) * CN_UNITS[ch]
            num = 0
        else:
            return None
    return section + num


def _clause_lines(text: str) -> str:
    """把行首「第X条」改写成「N. 」，其余行原样保留。"""
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = ARTICLE_RE.match(line)
        if m:
            n = cn2int(m.group(1))
            if n is not None:
                out.append(f"{n}. {line[m.end():].strip()}")
                continue
        out.append(line)
    return "\n".join(out)


def _count_numbered(text: str) -> int:
    return sum(1 for line in text.splitlines() if CLAUSE_RE.match(line))


def _segment(text: str, max_len: int = 180) -> str:
    """无编号时的兜底切分：按段落，超长段落按句号切，再统一编号。"""
    blocks: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if len(line) <= max_len:
            blocks.append(line)
            continue
        buf = ""
        for sent in SENT_RE.split(line):
            sent = sent.strip()
            if not sent:
                continue
            if buf and len(buf) + len(sent) > max_len:
                blocks.append(buf)
                buf = sent
            else:
                buf += sent
        if buf:
            blocks.append(buf)
    out: list[str] = []
    for block in blocks:
        while len(block) > 400:  # 完全无标点的长串硬切
            out.append(block[:400])
            block = block[400:]
        if block:
            out.append(block)
    return "\n".join(f"{i}. {b}" for i, b in enumerate(out, 1))


def normalize_contract_text(text: str) -> str:
    """规范化合同文本：换行统一 → 中文条号转数字 → 无编号时按段落编号。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT]
    if not text:
        return ""
    joined = _clause_lines(text)
    if _count_numbered(joined) >= 2:
        return joined
    return _segment(joined)
