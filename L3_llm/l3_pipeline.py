"""L3 层：条款 + 检索法条 → 结构化风险结论（DeepSeek-flash）。

流程：L2 向量检索 Top-k 法条 → 拼接标签体系 → LLM 输出 JSON → 结果规范化与校验。

用法：
  python L3_llm/l3_pipeline.py --input chinese_dataset_setup/data/final/test.jsonl --top-k 5
  python L3_llm/l3_pipeline.py --input ... --no-rag
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import chat_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
LAW_INDEX = ROOT / "law_faiss.index"
LAW_CHUNKS = ROOT / "law_chunks.txt"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
OUT_DIR = ROOT / "L3_llm" / "outputs"

QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百千零〇0-9]+条")
LAW_RE = re.compile(r"《([^》]+)》")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _cn2int(text: str) -> int:
    """中文数字转阿拉伯数字，支持 1~9999。"""
    if text.isdigit():
        return int(text)
    total, cur = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch in "十百千":
            unit = {"十": 10, "百": 100, "千": 1000}[ch]
            total += (cur or 1) * unit
            cur = 0
    return total + cur


def _article_nums(text: str) -> set[int]:
    """抽取文本中所有条号的数值，用于跨中/阿拉伯数字比对。"""
    return {_cn2int(m.group(0)[1:-1]) for m in ARTICLE_RE.finditer(text)}

SYSTEM_PROMPT = """你是中国劳动合同法律审查专家。给定劳动合同条款，判断是否存在法律风险。
要求：
1. risk_type 必须从【风险类型清单】中选择一个 ID；无风险填 NONE。
2. law_refs 只能引用【检索法条】中出现的条号，不得编造；没有依据时给空数组。
3. evidence 必须是【条款】原文中的连续子串，不得改写或概括。
4. reason 用不超过 80 字说明违法点或失衡点。
5. confidence 为 0 到 1 的小数。
只输出 JSON，不要输出其他内容。"""


def load_taxonomy() -> tuple[dict[str, dict], str]:
    tax = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    index: dict[str, dict] = {}
    lines: list[str] = []
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            index[rt["id"]] = {**rt, "category": cat["id"]}
            lines.append(f"{rt['id']}: {rt['name']}（{rt['level']}）")
    return index, "\n".join(lines)


def _law_name_match(a: str, b: str) -> bool:
    """法名允许简写，如 taxonomy 的「司法解释一」对应语料的「劳动争议司法解释一」。"""
    return a in b or b in a


def load_type_laws() -> dict[str, list[str]]:
    """把每个风险类型的 law_refs 映射到语料中的法条原文（类型驱动检索用）。"""
    tax = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    chunks = [l.strip() for l in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool: list[tuple[str, int, str]] = []
    for line in chunks:
        law, art = LAW_RE.search(line), ARTICLE_RE.search(line[:60])
        if law and art:
            pool.append((law.group(1), _cn2int(art.group(0)[1:-1]), line))

    out: dict[str, list[str]] = {}
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            items: list[str] = []
            for ref in rt.get("law_refs", []):
                art = ARTICLE_RE.search(ref)
                if not art:
                    continue
                law = ref[: art.start()].strip() or "劳动合同法"
                num = _cn2int(art.group(0)[1:-1])
                for name, n, line in pool:
                    if n == num and _law_name_match(law, name):
                        items.append(line)
                        break
            out[rt["id"]] = list(dict.fromkeys(items))
    return out


class LawRetriever:
    def __init__(self) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = [line.strip() for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
        # faiss 的 C++ 文件接口无法打开含中文的绝对路径，改用内存反序列化
        self.index = faiss.deserialize_index(np.frombuffer(LAW_INDEX.read_bytes(), dtype="uint8"))
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(f"索引与法条数量不一致: {self.index.ntotal} vs {len(self.chunks)}")
        self.model = SentenceTransformer(str(BGE_DIR), device="cuda")

    def search(self, text: str, k: int) -> list[dict]:
        vec = self.model.encode([QUERY_INSTRUCTION + text], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(vec, k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            idx = int(idx)
            if idx == -1 or idx >= len(self.chunks):
                continue
            results.append({"chunk_id": idx, "score": float(score), "text": self.chunks[idx]})
        return results


def build_messages(text: str, laws: list[dict], type_list: str, candidates: bool = False) -> list[dict]:
    if laws:
        law_block = "\n".join(f"[{i + 1}] {item['text']}" for i, item in enumerate(laws))
    else:
        law_block = "（无）"
    hint = "（下列为检索出的候选类型，若均不符合请填 NONE）" if candidates else ""
    user = (
        f"【条款】\n{text}\n\n"
        f"【检索法条】\n{law_block}\n\n"
        f"【风险类型清单】{hint}\n{type_list}\n\n"
        '输出格式：{"is_risk":0或1,"risk_type":"A1","law_refs":["第10条"],'
        '"evidence":"原文子串","reason":"...","confidence":0.8}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def normalize(obj: dict, text: str, laws: list[dict], type_index: dict[str, dict]) -> dict:
    raw_risk = obj.get("is_risk", 0)
    if isinstance(raw_risk, str):
        is_risk = 1 if raw_risk.strip().lower() in {"1", "true", "yes", "是"} else 0
    else:
        is_risk = int(bool(raw_risk))

    risk_type = str(obj.get("risk_type") or "NONE").strip().upper()
    invalid_type = risk_type not in type_index and risk_type != "NONE"
    if invalid_type:
        risk_type = "NONE"
    if not is_risk:
        risk_type = "NONE"

    refs = obj.get("law_refs") or []
    if isinstance(refs, str):
        refs = [refs]
    refs = [str(r).strip() for r in refs if str(r).strip()]

    # 检索文本与模型输出可能分别用中文/阿拉伯数字，按条号数值比对
    allowed = set()
    for item in laws:
        allowed.update(_article_nums(item["text"]))
    valid_refs = [r for r in refs if _article_nums(r) & allowed] if laws else []
    refs_checked = bool(laws) and bool(refs)

    evidence = str(obj.get("evidence") or "").strip()
    evidence_hit = bool(evidence) and evidence in text

    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = min(1.0, max(0.0, confidence))

    return {
        "is_risk": is_risk,
        "risk_type": risk_type,
        "law_refs": refs,
        "valid_law_refs": valid_refs,
        "refs_checked": refs_checked,
        "evidence": evidence,
        "evidence_hit": evidence_hit,
        "reason": str(obj.get("reason") or "")[:300],
        "confidence": confidence,
        "invalid_type": invalid_type,
    }


def classify_one(
    row: dict,
    retriever: LawRetriever | None,
    type_index: dict,
    type_list: str,
    top_k: int,
    provider: str = "deepseek",
    type_ranker=None,
    type_top_n: int = 0,
) -> dict:
    laws = retriever.search(row["text"], top_k) if retriever else []
    candidate_ids: list[str] = []
    used_list, is_candidate = type_list, False
    if type_ranker is not None:
        from type_ranker import format_type_list

        cands = type_ranker.candidates(row["text"], type_top_n)
        candidate_ids = [c["id"] for c in cands]
        used_list, is_candidate = format_type_list(cands), True
    messages = build_messages(row["text"], laws, used_list, candidates=is_candidate)
    started = time.time()
    error = ""
    obj: dict = {}
    for max_tokens in (1500, 2200):
        try:
            obj = chat_json(messages, max_tokens=max_tokens, temperature=0.0, provider=provider)
            error = ""
            break
        except Exception as exc:  # JSON 截断或网络异常，放宽输出上限再试一次
            error = f"{type(exc).__name__}: {str(exc)[:120]}"
            obj = {}
    latency = round(time.time() - started, 2)

    result = normalize(obj, row["text"], laws, type_index) if obj else {
        "is_risk": 0, "risk_type": "NONE", "law_refs": [], "valid_law_refs": [],
        "refs_checked": False, "evidence": "", "evidence_hit": False,
        "reason": "", "confidence": 0.0, "invalid_type": False,
    }
    return {
        "clause_id": row.get("clause_id"),
        "doc_id": row.get("doc_id"),
        "split": row.get("split", ""),
        "text": row["text"],
        "gold_label": int(row["label"]),
        "gold_type": row.get("risk_type", "NONE"),
        "retrieved": [{"chunk_id": l["chunk_id"], "score": round(l["score"], 4), "text": l["text"]} for l in laws],
        **result,
        "candidate_ids": candidate_ids,
        "gold_in_candidates": (row.get("risk_type", "NONE") in candidate_ids) if candidate_ids else None,
        "json_valid": bool(obj),
        "error": error,
        "latency_s": latency,
    }


def _ask(messages: list[dict], provider: str) -> tuple[dict, str]:
    """一次结构化问答，JSON 截断时放宽 max_tokens 重试。"""
    error = ""
    for max_tokens in (1500, 2200):
        try:
            return chat_json(messages, max_tokens=max_tokens, temperature=0.0, provider=provider), ""
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:120]}"
    return {}, error


def classify_type_driven(
    row: dict,
    type_ranker,
    type_top_n: int,
    type_laws: dict[str, list[str]],
    type_index: dict,
    provider: str = "deepseek",
) -> dict:
    """类型驱动检索：先选风险类型，再按该类型的 law_refs 取法条，二次确认。"""
    from type_ranker import format_type_list

    cands = type_ranker.candidates(row["text"], type_top_n)
    candidate_ids = [c["id"] for c in cands]
    cand_list = format_type_list(cands)
    started = time.time()

    obj1, err1 = _ask(build_messages(row["text"], [], cand_list, candidates=True), provider)
    pred_type = str(obj1.get("risk_type", "NONE") or "NONE")
    laws = [{"chunk_id": -1, "score": 1.0, "text": t} for t in type_laws.get(pred_type, [])]

    if laws:
        obj, error = _ask(build_messages(row["text"], laws, cand_list, candidates=True), provider)
        if not obj:  # 第二段失败时退回第一段结论
            obj, error = obj1, err1 or error
    else:
        obj, error = obj1, err1
    latency = round(time.time() - started, 2)

    result = normalize(obj, row["text"], laws, type_index) if obj else {
        "is_risk": 0, "risk_type": "NONE", "law_refs": [], "valid_law_refs": [],
        "refs_checked": False, "evidence": "", "evidence_hit": False,
        "reason": "", "confidence": 0.0, "invalid_type": False,
    }
    return {
        "clause_id": row.get("clause_id"),
        "doc_id": row.get("doc_id"),
        "split": row.get("split", ""),
        "text": row["text"],
        "gold_label": int(row["label"]),
        "gold_type": row.get("risk_type", "NONE"),
        "stage1_type": pred_type,
        "retrieved": [{"chunk_id": l["chunk_id"], "score": round(l["score"], 4), "text": l["text"]} for l in laws],
        **result,
        "candidate_ids": candidate_ids,
        "gold_in_candidates": (row.get("risk_type", "NONE") in candidate_ids) if candidate_ids else None,
        "json_valid": bool(obj),
        "error": error,
        "latency_s": latency,
    }


def build_retriever(mode: str = "dense"):
    """dense=原向量检索；hybrid/hybrid_rerank 见 L2_law/hybrid.py。"""
    if mode == "dense":
        return LawRetriever()
    sys.path.insert(0, str(ROOT / "L2_law"))
    from hybrid import HybridRetriever

    return HybridRetriever(mode=mode)


def run(
    rows: list[dict],
    top_k: int | None,
    workers: int = 8,
    log_prefix: str = "",
    provider: str = "deepseek",
    retriever_mode: str = "dense",
    type_top_n: int = 0,
    type_driven: bool = False,
) -> list[dict]:
    type_index, type_list = load_taxonomy()
    retriever = build_retriever(retriever_mode) if (top_k and not type_driven) else None
    type_ranker = None
    if type_top_n or type_driven:
        from type_ranker import TypeRanker

        type_ranker = TypeRanker()
    type_laws = load_type_laws() if type_driven else {}
    results: list[dict] = []
    fn = classify_type_driven if type_driven else classify_one
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if type_driven:
            futures = {
                pool.submit(fn, row, type_ranker, type_top_n or 8, type_laws, type_index, provider): i
                for i, row in enumerate(rows)
            }
        else:
            futures = {
                pool.submit(fn, row, retriever, type_index, type_list, top_k or 0, provider, type_ranker, type_top_n): i
                for i, row in enumerate(rows)
            }
        done = 0
        for future in as_completed(futures):
            results.append(future.result())
            done += 1
            if done % 20 == 0:
                print(f"{log_prefix}{done}/{len(rows)}", flush=True)
    # 按输入顺序重排，便于逐条核对
    by_id = {r["clause_id"]: r for r in results}
    return [by_id[row["clause_id"]] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 条款风险判定")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-rag", action="store_true", help="不检索法条，纯零样本")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--provider", default="deepseek", choices=["deepseek", "mimo", "qwen"])
    parser.add_argument("--retriever", default="dense", choices=["dense", "hybrid", "hybrid_rerank"])
    parser.add_argument("--type-top-n", type=int, default=0, help="候选风险类型数，0 表示给全部 49 类")
    parser.add_argument("--type-driven", action="store_true", help="类型驱动检索：先选类型再按其 law_refs 取法条")
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    top_k = None if args.no_rag else args.top_k
    results = run(
        rows, top_k, args.workers, provider=args.provider,
        retriever_mode=args.retriever, type_top_n=args.type_top_n, type_driven=args.type_driven,
    )

    tag = "" if args.provider == "deepseek" else f"_{args.provider}"
    out = args.output or (OUT_DIR / f"l3_pred{tag}_{'no_rag' if top_k is None else f'k{top_k}'}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(results)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
