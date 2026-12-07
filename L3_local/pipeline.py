"""L3 本地层：不调用任何 API，把 L1 条款分、8 类风险要素与 RAG 法条合成单合同报告。

流程：
  1. 条款切分（与数据构建同一套规则）
  2. L1（中文 RoBERTa + LoRA）给每条条款打分
  3. 合同级聚合：Top-3 条款均分 → 无/中/高 三档（阈值取自 L1 的 dev 选点报告）
  4. 8 类风险要素：关键词规则在条款上加权统计，得到合同级要素与对应条款
  5. RAG：条款文本先做 Top-k 稠密检索；引用则在「预测要素的 law_refs 候选池」内按
     条款-法条相似度排序取前 3，保证每条引用都能落到法条原文（可溯源）

用法：
  python L3_local/pipeline.py --contract-id Contract_00168
  python L3_local/pipeline.py --split test --limit 5 --out L3_local/outputs/reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L2_law"))
sys.path.insert(0, str(ROOT / "chinese_dataset_setup" / "src"))
from law_ref import parse_chunk, ref_matches_chunk, to_ref  # noqa: E402
from s7_import_nfec import split_clauses  # noqa: E402

DATA_DIR = ROOT / "data" / "nfec"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "nfec_taxonomy.yaml"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
LAW_INDEX = ROOT / "law_faiss.index"
LAW_CHUNKS = ROOT / "law_chunks.txt"
OUT_DIR = ROOT / "L3_local" / "outputs"
MAX_LEN = 192


def load_taxonomy() -> tuple[list[dict], dict]:
    """返回 8 类风险要素与合同级判定规则。"""
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    types = [rt for cat in tax["categories"] for rt in cat["risk_types"]]
    decision = tax.get("decision", {})
    return types, decision


def load_contracts() -> dict[str, dict]:
    path = DATA_DIR / "contracts.jsonl"
    if not path.exists():
        raise SystemExit("缺少 data/nfec/contracts.jsonl，请先运行 s7_import_nfec.py")
    return {c["contract_id"]: c for c in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


class L1Scorer:
    """加载 NFEC 微调后的 LoRA 权重，对条款打分。"""

    def __init__(self, weights: str | Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.weights = str(weights)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(weights))
        # transformers 能直接从适配器目录加载（内部转成 PEFT），与手动 PeftModel 结果一致
        self.model = AutoModelForSequenceClassification.from_pretrained(str(weights)).to(self.device).eval()

    def score(self, texts: list[str], batch: int = 64) -> np.ndarray:
        probs: list[float] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], truncation=True, max_length=MAX_LEN,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                probs.extend(torch.softmax(logits, -1)[:, 1].float().cpu().tolist())
        return np.asarray(probs, dtype="float32")


class LawBook:
    """法条检索与定向引用：bge-small-zh-v1.5 + faiss，中文路径用字节反序列化。"""

    def __init__(self, law_k: int = 5) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.law_k = law_k
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(str(BGE_DIR), device=self.device)
        self.index = faiss.deserialize_index(np.frombuffer(LAW_INDEX.read_bytes(), dtype="uint8"))
        self.lines = [line for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.by_ref: dict[str, str] = {}

    def bind_types(self, types: list[dict]) -> None:
        """把标签体系里的引用串映射到语料原文，作为定向引用的候选池。"""
        for t in types:
            for ref in t.get("law_refs", []):
                if ref in self.by_ref:
                    continue
                for line in self.lines:
                    if ref_matches_chunk(ref, line):
                        self.by_ref[ref] = line
                        break

    def search(self, texts: list[str]) -> list[list[dict]]:
        """原始稠密检索，用于观察召回；无要素时也作为引用兜底。"""
        if not texts:
            return []
        vecs = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        scores, idx = self.index.search(vecs, self.law_k)
        out: list[list[dict]] = []
        for row_s, row_i in zip(scores, idx):
            hits = []
            for s, i in zip(row_s, row_i):
                if 0 <= i < len(self.lines):
                    line = self.lines[i]
                    hits.append({"ref": to_ref(line), "law": (parse_chunk(line) or {}).get("law", ""),
                                 "text": line, "score": round(float(s), 4), "in_scope": False})
            out.append(hits)
        return out

    def cite(self, text: str, refs: list[str], keep: int = 3) -> list[dict]:
        """在候选池内按条款-法条相似度排序取前 keep 条，确保引用可回溯到原文。"""
        cand: list[str] = []
        seen: set[str] = set()
        for ref in refs:
            line = self.by_ref.get(ref)
            if line and line not in seen:
                seen.add(line)
                cand.append(line)
        if not cand:
            return []
        vecs = self.model.encode([text] + cand, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        sims = vecs[1:] @ vecs[0]
        order = np.argsort(-sims)[:keep]
        return [{"ref": to_ref(cand[i]), "law": (parse_chunk(cand[i]) or {}).get("law", ""),
                 "text": cand[i], "score": round(float(sims[i]), 4), "in_scope": True}
                for i in order]


def type_scores(clauses: list[dict], types: list[dict]) -> tuple[dict[str, float], dict[str, list[int]]]:
    """按条款得分加权统计 8 类关键词命中：score_t = Σ p(条款) * min(命中数, 3)。

    实测加低分过滤（如 p<0.5 不计）能把要素 micro-F1 提高 1 个点，但同时让三档
    macro-F1 降 1.6 个点、引用在域率从 1.000 掉到 0.955，净收益为负，故不过滤。
    """
    scores: dict[str, float] = {t["name"]: 0.0 for t in types}
    where: dict[str, list[int]] = {t["name"]: [] for t in types}
    for c in clauses:
        for t in types:
            hits = sum(1 for kw in t.get("keywords", []) if kw in c["text"])
            if hits:
                scores[t["name"]] += c["score"] * min(hits, 3)
                where[t["name"]].append(c["clause_no"])
    return scores, where


def predict_contract(contract: dict, scorer: L1Scorer, book: LawBook, types: list[dict],
                     decision: dict | None = None, top_k: int = 3, type_rel: float = 0.35) -> dict:
    decision = decision or {"none_threshold": 0.30, "dominant_rel": 0.80, "high_dominant_types": 3}
    parts = split_clauses(contract["full_text"])
    clauses = [{"clause_no": no, "text": text} for no, text in sorted(parts.items())]
    probs = scorer.score([c["text"] for c in clauses])
    for c, p in zip(clauses, probs):
        c["score"] = round(float(p), 4)

    ranked = sorted(clauses, key=lambda x: x["score"], reverse=True)
    top = ranked[:top_k]
    contract_score = float(np.mean([c["score"] for c in top])) if top else 0.0

    predicted_types: list[dict] = []
    raw_type, where = type_scores(clauses, types)
    peak = max(raw_type.values()) if raw_type else 0.0
    for t in types:
        rel = raw_type[t["name"]] / peak if peak else 0.0
        if rel >= type_rel and raw_type[t["name"]] > 0:
            predicted_types.append({
                "id": t["id"], "name": t["name"], "score": round(rel, 4),
                "clauses": sorted(set(where[t["name"]]))[:8], "law_refs": t.get("law_refs", []),
            })
    predicted_types.sort(key=lambda x: x["score"], reverse=True)

    n_dominant = sum(1 for t in predicted_types if t["score"] >= decision["dominant_rel"])
    if contract_score < decision["none_threshold"]:
        level = "无风险"
    elif n_dominant >= decision["high_dominant_types"]:
        level = "高风险"
    else:
        level = "中风险"

    risk_clauses: list[dict] = []
    if level != "无风险":
        ref_pool = [r for t in predicted_types for r in t["law_refs"]]
        raw_hits = book.search([c["text"] for c in top])
        for c, hits in zip(top, raw_hits):
            ctypes = [t["name"] for t in types if any(kw in c["text"] for kw in t.get("keywords", []))]
            refs = [r for t in predicted_types if t["name"] in ctypes for r in t["law_refs"]] or ref_pool
            laws = book.cite(c["text"], refs) or hits[:3]
            risk_clauses.append({
                "clause_no": c["clause_no"], "text": c["text"], "score": c["score"],
                "risk_types": ctypes[:4], "laws": laws,
            })
    else:
        predicted_types = []

    return {
        "contract_id": contract["contract_id"],
        "contract_title": contract.get("title", ""),
        "contract_category": contract.get("category", ""),
        "clause_count": len(clauses),
        "prediction": {
            "risk_level": level,
            "has_risk": level != "无风险",
            "risk_score": round(contract_score, 4),
            "dominant_types": n_dominant,
            "rule": decision,
            "top_k": top_k,
        },
        "risk_types": predicted_types,
        "risk_clauses": risk_clauses,
        "meta": {"weights": scorer.weights, "retriever": "bge-small-zh-v1.5/faiss",
                 "law_k": book.law_k, "citation_pool": "type_law_refs", "rag": True,
                 "type_rule": "keyword_weighted", "type_rel_threshold": type_rel},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-id", default="", help="单个合同 ID")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=0, help="按 split 批量时最多处理多少份")
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--top-k", type=int, default=3, help="合同级聚合的条款数")
    parser.add_argument("--law-k", type=int, default=5, help="每条风险条款的原始检索条数")
    parser.add_argument("--type-rel", type=float, default=0.35, help="要素相对得分阈值")
    parser.add_argument("--out", default=str(OUT_DIR / "reports"))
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
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for contract in targets:
        report = predict_contract(contract, scorer, book, types, decision, args.top_k, args.type_rel)
        path = out_dir / f"{contract['contract_id']}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{contract['contract_id']} -> {report['prediction']['risk_level']} "
              f"score={report['prediction']['risk_score']} types={[t['name'] for t in report['risk_types']]}",
              flush=True)
    print(f"写入 {len(targets)} 份报告到 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
