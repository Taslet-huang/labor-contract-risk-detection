"""L2 法条语料构建：抓取权威原文 → 按条切分 → 重建向量索引。

产物（写回工作区根目录，保持与 L3 的既有契约）：
  law_chunks.txt    每行一条法条，格式 `《法名》第X条 正文`
  law_faiss.index   bge-small-zh-v1.5 归一化向量 + IndexFlatIP

用法：
  python L2_law/build_index.py --check      # 只校验 taxonomy 引用覆盖，不重建
  python L2_law/build_index.py              # 抓取 + 重建（已有 raw 缓存时直接复用）
  python L2_law/build_index.py --force      # 强制重新下载

注意：本文本仅用于检索，不构成法律意见；条文以官方发布为准。
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources.yaml"
RAW_DIR = HERE / "raw"
CORPUS_DIR = HERE / "corpus"
LAW_CHUNKS = ROOT / "law_chunks.txt"
LAW_INDEX = ROOT / "law_faiss.index"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
TAXONOMY_NFEC = ROOT / "chinese_dataset_setup" / "config" / "nfec_taxonomy.yaml"

CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
ARTICLE_RE = re.compile(r"第([一二三四五六七八九十百千零〇0-9]+)条")


def cn2int(text: str) -> int:
    """中文数字转阿拉伯数字，支持 1~9999。"""
    if text.isdigit():
        return int(text)
    total, cur = 0, 0
    for ch in text:
        if ch in CN_DIGITS:
            cur = CN_DIGITS[ch]
        elif ch == "十":
            total += (cur or 1) * 10
            cur = 0
        elif ch == "百":
            total += (cur or 1) * 100
            cur = 0
        elif ch == "千":
            total += (cur or 1) * 1000
            cur = 0
    return total + cur


def int2cn(num: int) -> str:
    """阿拉伯数字转中文条号（1~9999）。"""
    digits = "零一二三四五六七八九"
    if num < 10:
        return digits[num]
    units = [(1000, "千"), (100, "百"), (10, "十")]
    out, rest, zero = "", num, False
    for value, unit in units:
        q, rest = divmod(rest, value)
        if q:
            if zero:
                out += "零"
                zero = False
            # 10~19 读作“十四”而不是“一十四”
            if value == 10 and q == 1 and not out:
                out += "十"
            else:
                out += digits[q] + unit
        elif out:
            zero = True
    if rest:
        if zero:
            out += "零"
        out += digits[rest]
    return out


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?i)</(p|div|li|tr|h\d)>", "\n", raw)
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html.unescape(text).replace("\u3000", " ").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


NOISE_MARKERS = (
    "上一篇", "下一篇", "信息来源", "来源：", "打印本页", "打印",
    "关闭窗口", "扫一扫", "责任编辑", "相关稿件", "网站地图", "主办单位", "ICP备",
    "中华人民共和国主席令", "全国人民代表大会常务委员会关于修改",
    "政策原文", "政务服务", "新闻发布会", "政策解读", "数字人解读",
    "媒体解读", "在线访谈", "电脑版", "手机版",
    "关闭本页", "打印本页", "end-->", "政策解读", "政策图解",
)
CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百]+章")


def _clean_body(parts: list[str]) -> str:
    """拼接同一条文的多个段落，补回被 HTML 换行吞掉的句读。"""
    text = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if text and text[-1] not in "。；：！？、，":
            text += "：" if part.startswith(("（", "(")) else "。"
        text += part
    for marker in NOISE_MARKERS:
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx]
    return text.strip()


def _parse_runs(text: str) -> list[dict[int, str]]:
    """按行首条号递增切分；页面重复排版时自然形成多个候选 run。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    runs: list[dict[int, str]] = []
    cur: dict[int, str] = {}
    expected: int | None = None
    parts: list[str] = []
    for line in lines:
        m = ARTICLE_RE.match(line)
        if m:
            num = cn2int(m.group(1))
            body = line[m.end():].lstrip(" 、。:：")
            if expected is None:
                expected, parts = num, [body]
            elif num == expected + 1:
                cur[expected] = _clean_body(parts)
                expected, parts = num, [body]
            elif num <= expected:
                # 条号回退说明遇到重复排版或目录结束，收束当前 run 后重开
                cur[expected] = _clean_body(parts)
                runs.append(cur)
                cur, expected, parts = {}, num, [body]
            else:
                # 条号跳跃但未连续，按正文续写处理，避免误切内部引用
                parts.append(line)
        elif CHAPTER_RE.match(line):
            continue  # 章节标题单独成行，跳过，避免混入上一条正文
        elif expected is not None:
            parts.append(line)
    if expected is not None:
        cur[expected] = _clean_body(parts)
        runs.append(cur)
    return runs


def parse_articles(text: str) -> dict[int, str]:
    """按条号递增抽取完整条文，优先选择正文最全的一个排版副本。

    与旧实现的区别：只在行首识别条号，条文内部的“本法第三十九条”不会被当成新条起点。
    """
    runs = _parse_runs(text)
    if not runs:
        return {}
    # 多副本页面按条取最长正文：目录页的条目很短，不会覆盖正文
    merged: dict[int, str] = {}
    for run in runs:
        for num, body in run.items():
            if len(body) > len(merged.get(num, "")):
                merged[num] = body
    return merged


SECTION_RE = re.compile(r"^([一二三四五六七八九十]+)、")
ITEM_RE = re.compile(r"^（([一二三四五六七八九十]+)）")


def parse_policy(text: str) -> list[str]:
    """解析「一、…（一）…」式政策文件，按章节 + 分项切块。

    这类文件不用「第X条」，条号正则无法识别，因此单独解析；同一分项在页面上
    常重复排版（PC/移动端各一份），按分项取最长正文去重。
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sections: list[tuple[str, str]] = []          # (章节序号, 章节标题正文)
    items: dict[str, list[str]] = {}              # (章节序号, 分项序号) -> [正文]
    cur_sec: str | None = None
    cur_item: tuple[str, str] | None = None
    body: list[str] = []
    sec_body: list[str] = []

    def flush_item() -> None:
        nonlocal body
        if cur_item and body:
            key = f"{cur_item[0]}|{cur_item[1]}"
            text_ = _clean_body(body)
            items.setdefault(key, []).append(text_)
        body = []

    def flush_sec() -> None:
        nonlocal sec_body
        if cur_sec and sec_body:
            sections.append((cur_sec, _clean_body(sec_body)))
        sec_body = []

    for line in lines:
        m_sec = SECTION_RE.match(line)
        m_item = ITEM_RE.match(line)
        if m_sec:
            flush_item()
            flush_sec()
            cur_sec, cur_item = m_sec.group(1), None
            sec_body = [line[m_sec.end():].strip()]
        elif m_item:
            flush_item()
            cur_item = (cur_sec or "", m_item.group(1))
            body = [line[m_item.end():].strip()]
        elif cur_item:
            body.append(line)
        elif cur_sec:
            sec_body.append(line)
    flush_item()
    flush_sec()

    chunks: list[str] = []
    for sec, text_ in sections:
        if len(text_) >= 4:  # 纯章节标题没有检索价值，跳过
            chunks.append(f"{sec}、{text_}")
    for key, texts in items.items():
        sec, item = key.split("|")
        best = max(texts, key=len)
        if len(best) < 2:
            continue
        chunks.append(f"{sec}、（{item}）{best}" if sec else f"（{item}）{best}")
    # 页面重复排版会让同一章节出现两次，按前缀去重
    seen: set[str] = set()
    out: list[str] = []
    for line in chunks:
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def fetch(key: str, meta: dict, force: bool) -> str:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"{key}.html"
    if cache.exists() and not force:
        return cache.read_text(encoding="utf-8", errors="ignore")
    resp = requests.get(meta["url"], timeout=40, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding
    cache.write_text(resp.text, encoding="utf-8")
    return resp.text


def build_corpus(force: bool) -> list[tuple[str, str]]:
    meta_all = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["laws"]
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    chunks: list[tuple[str, str]] = []
    summary = []
    for key, meta in meta_all.items():
        name = meta["name"]
        try:
            if meta.get("manual"):
                path = HERE / "manual" / meta["manual"]
                lines = [
                    l.strip() for l in path.read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.startswith("#")
                ]
                (CORPUS_DIR / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                chunks.extend((name, line) for line in lines)
                summary.append((key, name, len(lines)))
                continue
            text = html_to_text(fetch(key, meta, force))
            if meta.get("style") == "policy":
                # 政策文件按「一、…（一）…」切块，不用第X条
                lines = [f"《{name}》{chunk}" for chunk in parse_policy(text)]
                (CORPUS_DIR / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                chunks.extend((name, line) for line in lines)
                summary.append((key, name, len(lines)))
                continue
            articles = parse_articles(text)
            keep = {int(x) for x in meta.get("keep") or []}
            if keep:
                articles = {n: t for n, t in articles.items() if n in keep}
            lines = [f"《{name}》第{int2cn(n)}条 {t}" for n, t in sorted(articles.items())]
            (CORPUS_DIR / f"{key}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            chunks.extend((name, line) for line in lines)
            summary.append((key, name, len(articles)))
        except Exception as exc:
            print(f"[FAIL] {key} {name}: {type(exc).__name__}: {exc}", flush=True)
    print("\n=== 抓取结果 ===", flush=True)
    for key, name, n in summary:
        print(f"  {name:12s} {n:4d} 条")
    return chunks


POLICY_REF_RE = re.compile(r"^([一二三四五六七八九十]+)、(?:（([一二三四五六七八九十]+)）)?")
LAW_NAME_RE = re.compile(r"《([^》]+)》")


def _index_refs(chunks: list[tuple[str, str]]) -> list[tuple[str, str, int, int | None]]:
    """把语料行解析成 (法名, 类型, 章/条号, 分项号)，类型为 art 或 policy。"""
    refs = []
    for name, line in chunks:
        m_pol = re.match(r"^《([^》]+)》([一二三四五六七八九十]+)、(?:（([一二三四五六七八九十]+)）)?", line)
        if name and m_pol:
            refs.append((m_pol.group(1), "policy", cn2int(m_pol.group(2)),
                         cn2int(m_pol.group(3)) if m_pol.group(3) else None))
            continue
        m = ARTICLE_RE.search(line)
        if name and m and line.startswith("《"):
            refs.append((name, "art", cn2int(m.group(1)), None))
    return refs


def check_coverage(chunks: list[tuple[str, str]], tax_path: Path | None = None) -> int:
    """校验 taxonomy 每个 law_ref 都能在语料中找到。"""
    tax = yaml.safe_load((tax_path or TAXONOMY).read_text(encoding="utf-8"))
    pool = _index_refs(chunks)
    missing = []
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            for ref in rt.get("law_refs", []):
                m_name = LAW_NAME_RE.search(ref)
                law = m_name.group(1) if m_name else "劳动合同法"
                rest = ref[m_name.end():] if m_name else ref
                m_art = ARTICLE_RE.search(rest)
                m_pol = POLICY_REF_RE.search(rest.strip())
                if m_art:
                    num = cn2int(m_art.group(1))
                    hit = any(k == "art" and n == num and (law in nm or nm in law) for nm, k, n, _ in pool)
                elif m_pol:
                    sec = cn2int(m_pol.group(1))
                    item = cn2int(m_pol.group(2)) if m_pol.group(2) else None
                    hit = any(k == "policy" and n == sec and (item is None or it == item)
                              and (law in nm or nm in law) for nm, k, n, it in pool)
                else:
                    continue
                # 名称允许简写（如"司法解释一"对应"劳动争议司法解释一"）
                if not hit:
                    missing.append(f"{rt['id']}:{ref}")
    print(f"\n=== 覆盖校验 === 缺失 {len(missing)} 项", flush=True)
    if missing:
        print("  " + ", ".join(missing[:40]), flush=True)
    return len(missing)


def build_index(chunks: list[tuple[str, str]]) -> None:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    lines = [line for _, line in chunks]
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = SentenceTransformer(str(BGE_DIR), device=device)
    vecs = model.encode(lines, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    LAW_CHUNKS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LAW_INDEX.write_bytes(faiss.serialize_index(index).tobytes())
    print(f"\n写入 {LAW_CHUNKS.name}（{len(lines)} 行）与 {LAW_INDEX.name}（{index.ntotal} 向量）", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="忽略 raw 缓存重新下载")
    parser.add_argument("--check", action="store_true", help="只做覆盖校验")
    parser.add_argument("--taxonomy", default="", help="校验用的标签体系，默认 NFEC 8 类")
    args = parser.parse_args()

    tax_path = Path(args.taxonomy) if args.taxonomy else TAXONOMY_NFEC

    if args.check:
        lines = LAW_CHUNKS.read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines if line.strip()]
        check_coverage([(LAW_NAME_RE.match(line).group(1), line) for line in lines], tax_path)
        return

    chunks = build_corpus(args.force)
    if not chunks:
        sys.exit("未抓取到任何法条，请检查网络或 sources.yaml")
    build_index(chunks)
    check_coverage(chunks, tax_path)


if __name__ == "__main__":
    main()
