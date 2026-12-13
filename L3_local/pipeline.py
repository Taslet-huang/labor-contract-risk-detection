"""L3 本地层：不调用任何 API，把 L1 条款分、8 类风险要素与 RAG 法条合成单合同报告。

流程：
  1. 条款切分（与数据构建同一套规则）
  2. L1（中文 RoBERTa + LoRA）给每条条款打分
  3. 合同级聚合：Top-3 条款均分 → 无/中/高 三档（阈值取自 L1 的 dev 选点报告）
  4. 8 类风险要素：关键词规则在条款上加权统计，得到合同级要素与对应条款
  5. RAG：条款文本先做 Top-k 稠密检索；引用则在「预测要素的 law_refs 候选池」内按
     条款-法条相似度排序取前 3，保证每条引用都能落到法条原文（可溯源）

Self-RAG 模式（--self-rag，默认关闭，关闭时判定指标与旧版一致，仅在报告里多一个
retrieval 追踪字段）：
  - 检索门（RetrieveGate）：按 L1 分数 + 要素关键词命中为每条条款选择路由
      skip（低分且无要素关键词，不检索）/ type_directed（有预测要素，只在候选池内引）/
      dense（无要素但分数够，走稠密检索兜底）
  - 自我批判（SelfRAGCritic）：检查引用是否缺失或相似度不足
  - 纠错重检：批判不通过时用「条款 + 要素名 + 要素关键词」扩展查询，在候选池内重排，
    最多 max_rounds 轮；仍不达标则保留原引用并标记 unresolved，供审计

用法：
  python L3_local/pipeline.py --contract-id Contract_00168
  python L3_local/pipeline.py --split test --limit 5 --out L3_local/outputs/reports
  python L3_local/pipeline.py --split test --self-rag --tag selfrag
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
BASE_MODEL = ROOT / "chinese-roberta-local"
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
    """加载 NFEC 微调后的 LoRA 权重，对条款打分。

    适配器里的 base_model_name_or_path 是旧机器的绝对路径，不可直接 from_pretrained，
    故先加载本地底座，再挂 PEFT 适配器（与 AGENTS.md 的加载顺序一致）。
    """

    def __init__(self, weights: str | Path, base_model: str | Path | None = None) -> None:
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.weights = str(weights)
        base = Path(base_model or BASE_MODEL)
        if not base.is_absolute():
            base = ROOT / base
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(weights))
        backbone = AutoModelForSequenceClassification.from_pretrained(str(base), num_labels=2)
        self.model = PeftModel.from_pretrained(backbone, str(weights)).to(self.device).eval()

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

    def encode(self, texts: list[str]) -> np.ndarray:
        """归一化向量编码，检索与要素语义证据共用。"""
        vecs = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def type_centroids(self, types: list[dict], source: str = "law_refs") -> dict[str, np.ndarray]:
        """每个风险要素的语义原型。

        source="law_refs"：其 law_refs 法条文本向量的均值（实测区分度差，仅留作消融）；
        source="criteria"：判定标准描述的向量（区分度最好，默认用于要素语义证据）。
        """
        attr = "_centroids" if source == "law_refs" else "_criteria_centroids"
        cache = getattr(self, attr, None)
        if cache is not None:
            return cache
        out: dict[str, np.ndarray] = {}
        for t in types:
            if source == "law_refs":
                texts = [self.by_ref[r] for r in t.get("law_refs", []) if r in self.by_ref]
                if not texts:
                    texts = [t.get("criteria", t["name"])]
                vecs = self.encode(texts)
                c = vecs.mean(axis=0)
                norm = np.linalg.norm(c)
                out[t["name"]] = c / norm if norm else c
            else:
                vec = self.encode([t.get("criteria") or t["name"]])[0]
                out[t["name"]] = vec
        setattr(self, attr, out)
        return out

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

    def cite(self, text: str, refs: list[str], keep: int = 3, query: str | None = None) -> list[dict]:
        """在候选池内按条款-法条相似度排序取前 keep 条，确保引用可回溯到原文。

        query 缺省用条款文本；Self-RAG 纠错轮会传入扩展查询（条款 + 要素名 + 关键词）。
        """
        cand: list[str] = []
        seen: set[str] = set()
        for ref in refs:
            line = self.by_ref.get(ref)
            if line and line not in seen:
                seen.add(line)
                cand.append(line)
        if not cand:
            return []
        vecs = self.model.encode([query or text] + cand, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        sims = vecs[1:] @ vecs[0]
        order = np.argsort(-sims)[:keep]
        return [{"ref": to_ref(cand[i]), "law": (parse_chunk(cand[i]) or {}).get("law", ""),
                 "text": cand[i], "score": round(float(sims[i]), 4), "in_scope": True}
                for i in order]


MODAL_CUES = ("有权", "应当", "必须", "不得", "视为", "一律", "概不", "不予", "无条件")


def gate_features(text: str, score: float, types: list[dict]) -> list[float]:
    """检索门的输入特征（训练与推理共用，保证口径一致）。

    刻意只用「条款文本 + L1 分数 + 全量要素关键词」：不依赖预测结果，
    避免训练与推理的特征分布不一致；预测要素只用于选择 type_directed 路径。
    """
    hits = [sum(1 for kw in t.get("keywords", []) if kw in text) for t in types]
    kw_total = sum(hits)
    kw_types = sum(1 for h in hits if h > 0)
    kw_max = max(hits) if hits else 0
    return [
        float(score),
        min(kw_total, 10) / 10.0,
        kw_types / max(len(types), 1),
        min(kw_max, 3) / 3.0,
        min(len(text), 300) / 300.0,
        1.0 if any(c in text for c in MODAL_CUES) else 0.0,
        float(score) * (1.0 if kw_types > 0 else 0.0),
    ]


GATE_FEATURE_NAMES = ["l1_score", "kw_total", "kw_type_ratio", "kw_max",
                      "length", "modal_cue", "score_x_kw"]


class RetrieveGate:
    """Self-RAG 检索决策门：判断一条条款是否需要检索、走哪条检索路径。

    两种模式：
      clf=None  规则门（旧口径）：score < score_min 且无要素关键词 → skip
      clf!=None 可学习门：逻辑回归输出「需要法条支撑」概率，p < thr → skip；
                其余路由仍按预测要素决定（type_directed / dense），与规则门一致

    信号：
      score     L1 条款风险概率
      kw_hits   该条款命中的要素关键词数
      typed     该条款命中的「已预测且带 law_refs」的要素
    """

    def __init__(self, score_min: float = 0.30, kw_min: int = 1,
                 clf=None, thr: float = 0.5, types: list[dict] | None = None,
                 model_path: str | None = None) -> None:
        self.score_min = score_min
        self.kw_min = kw_min
        self.thr = thr
        self.types = types or []
        self.model_path = model_path
        self.clf = clf
        if self.clf is None and model_path:
            import joblib
            path = Path(model_path)
            if not path.is_absolute():
                path = ROOT / path
            self.clf = joblib.load(path)

    def need_prob(self, text: str, score: float) -> float | None:
        if self.clf is None:
            return None
        feats = np.asarray([gate_features(text, score, self.types)], dtype="float32")
        return float(self.clf.predict_proba(feats)[0, 1])

    def route(self, text: str, score: float, typed: list[dict]) -> dict:
        kw_hits = sum(1 for t in typed for kw in t.get("keywords", []) if kw in text)
        p_need = self.need_prob(text, score)
        signals = {"score": round(float(score), 4), "kw_hits": kw_hits,
                   "typed": [t["name"] for t in typed], "gate": "learned" if p_need is not None else "rule"}
        if p_need is not None:
            signals["need_prob"] = round(p_need, 4)
            skip = p_need < self.thr
            skip_reason = f"可学习门 need_prob<{self.thr}"
        else:
            skip = score < self.score_min and kw_hits == 0
            skip_reason = "低分且无要素关键词"
        if skip:
            return {"route": "skip", "reason": skip_reason, "signals": signals}
        if typed and kw_hits >= self.kw_min:
            return {"route": "type_directed", "reason": "命中预测要素", "signals": signals}
        if typed:
            return {"route": "type_directed", "reason": "命中预测要素(弱)",
                    "signals": signals}
        return {"route": "dense", "reason": "无要素但有风险分", "signals": signals}


class SelfRAGCritic:
    """Self-RAG 自我批判 + 纠错重检。

    批判信号：
      no_candidate_ref  预测要素没有可用 law_refs（候选池为空）
      no_citation       候选池非空但一条引用都没取到
      weak_support      引用的最低相似度 < sim_min（法条不足以支持该条款）
    纠错：用「条款 + 要素名 + 前若干关键词」作扩展查询，在候选池内重排，最多 max_rounds 轮；
    仅在最低相似度提升时采纳，否则保留原引用并记为 unresolved。
    """

    def __init__(self, sim_min: float = 0.40, max_rounds: int = 2) -> None:
        self.sim_min = sim_min
        self.max_rounds = max_rounds

    def critique(self, citations: list[dict], refs: list[str]) -> list[str]:
        issues: list[str] = []
        if not refs:
            issues.append("no_candidate_ref")
        if not citations:
            issues.append("no_citation")
        elif min(x["score"] for x in citations) < self.sim_min:
            issues.append("weak_support")
        return issues

    def expand(self, text: str, typed: list[dict], per_type: int = 6) -> str:
        extra = [t["name"] for t in typed]
        extra += [kw for t in typed for kw in t.get("keywords", [])[:per_type]]
        return text + " " + " ".join(extra)

    def correct(self, book: LawBook, text: str, refs: list[str], typed: list[dict],
                citations: list[dict], rounds: int) -> tuple[list[dict], int, bool]:
        """返回 (引用, 实际轮数, 是否 unresolved)。"""
        best = citations
        best_min = min((x["score"] for x in best), default=0.0)
        query = self.expand(text, typed)
        while rounds < self.max_rounds:
            trial = book.cite(text, refs, query=query)
            if not trial:
                break
            rounds += 1
            trial_min = min(x["score"] for x in trial)
            if trial_min > best_min:
                best, best_min = trial, trial_min
            if best_min >= self.sim_min:
                break
        return best, rounds, bool(best) and best_min < self.sim_min


def semantic_evidence(clauses: list[dict], types: list[dict], book: LawBook,
                      floor: float = 0.35, source: str = "criteria") -> dict[tuple[int, str], float]:
    """条款-要素语义证据：条款向量与要素原型的余弦相似度，截断到 [0,1]。

    原型默认取 criteria（判定标准），实测比 law_refs 的区分度高得多；
    floor 以下的相似度视为噪声，线性映射到 0。
    """
    cents = book.type_centroids(types, source)
    names = [t["name"] for t in types]
    mat = np.stack([cents[n] for n in names])
    vecs = book.encode([c["text"] for c in clauses])
    sims = vecs @ mat.T
    out: dict[tuple[int, str], float] = {}
    for i, c in enumerate(clauses):
        for j, name in enumerate(names):
            out[(c["clause_no"], name)] = max(0.0, (float(sims[i, j]) - floor) / (1.0 - floor))
    return out


def type_scores(clauses: list[dict], types: list[dict],
                sem: dict[tuple[int, str], float] | None = None,
                sem_lambda: float = 0.0) -> tuple[dict[str, float], dict[str, list[int]]]:
    """8 类要素打分：score_t = Σ p(条款) * (关键词覆盖率 + λ * 语义证据)。

    关键词覆盖率 = min(命中数, 3) / 3；λ=0 时与旧口径的相对得分完全一致（只差统一缩放）。
    sem_lambda>0 时，语义证据可让「关键词缺失但语义贴近法条」的条款也贡献分数。
    """
    scores: dict[str, float] = {t["name"]: 0.0 for t in types}
    where: dict[str, list[int]] = {t["name"]: [] for t in types}
    for c in clauses:
        for t in types:
            name = t["name"]
            hits = sum(1 for kw in t.get("keywords", []) if kw in c["text"])
            kw = min(hits, 3) / 3.0
            sv = sem.get((c["clause_no"], name), 0.0) if sem else 0.0
            score = kw + sem_lambda * sv
            if score > 0:
                scores[name] += c["score"] * score
            if hits or sv >= 0.55:
                where[name].append(c["clause_no"])
    return scores, where


def predict_contract(contract: dict, scorer: L1Scorer, book: LawBook, types: list[dict],
                     decision: dict | None = None, top_k: int = 3, type_rel: float = 0.35,
                     gate: RetrieveGate | None = None,
                     critic: SelfRAGCritic | None = None,
                     sem_lambda: float = 0.0,
                     sem_source: str = "criteria") -> dict:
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
    sem = semantic_evidence(clauses, types, book, source=sem_source) if sem_lambda > 0 else None
    raw_type, where = type_scores(clauses, types, sem, sem_lambda)
    peak = max(raw_type.values()) if raw_type else 0.0
    # 三档的「主导要素数」只用关键词分统计：语义证据只扩要素集合，不得改变风险分级
    kw_only, _ = type_scores(clauses, types) if sem is not None else (raw_type, where)
    kw_peak = max(kw_only.values()) if kw_only else 0.0
    for t in types:
        rel = raw_type[t["name"]] / peak if peak else 0.0
        if rel >= type_rel and raw_type[t["name"]] > 0:
            predicted_types.append({
                "id": t["id"], "name": t["name"], "score": round(rel, 4),
                "clauses": sorted(set(where[t["name"]]))[:8], "law_refs": t.get("law_refs", []),
            })
    predicted_types.sort(key=lambda x: x["score"], reverse=True)

    n_dominant = sum(1 for t in types
                     if kw_peak and kw_only[t["name"]] / kw_peak >= decision["dominant_rel"])
    if contract_score < decision["none_threshold"]:
        level = "无风险"
    elif n_dominant >= decision["high_dominant_types"]:
        level = "高风险"
    else:
        level = "中风险"

    risk_clauses: list[dict] = []
    rag_stats = {"retrieval_calls": 0, "gated_skip": 0, "type_directed": 0,
                 "dense": 0, "corrected": 0, "unresolved": 0, "weak_support": 0}
    if level != "无风险":
        ref_pool = [r for t in predicted_types for r in t["law_refs"]]
        plans: list[tuple[dict, list[str], list[dict], dict | None]] = []
        for c in top:
            cobj = [t for t in types if any(kw in c["text"] for kw in t.get("keywords", []))]
            typed = [t for t in predicted_types if t["name"] in {x["name"] for x in cobj}
                     and t.get("law_refs")]
            info = gate.route(c["text"], c["score"], typed) if gate else None
            plans.append((c, [t["name"] for t in cobj], typed, info))

        # 只有 dense 路由才付出一次稠密检索的代价（Self-RAG 的按需检索）
        dense_idx = [i for i, (_, _, _, info) in enumerate(plans)
                     if info is None or info["route"] == "dense"]
        raw_hits: dict[int, list[dict]] = {}
        if dense_idx:
            hits = book.search([plans[i][0]["text"] for i in dense_idx])
            raw_hits = dict(zip(dense_idx, hits))
            rag_stats["retrieval_calls"] += len(dense_idx)

        for i, (c, cnames, typed, info) in enumerate(plans):
            refs = [r for t in typed for r in t["law_refs"]] or ref_pool
            route = info["route"] if info else "legacy"
            if route == "skip":
                rag_stats["gated_skip"] += 1
                risk_clauses.append({
                    "clause_no": c["clause_no"], "text": c["text"], "score": c["score"],
                    "risk_types": cnames[:4], "laws": [],
                    "retrieval": {"route": "skip", "reason": info["reason"],
                                  "signals": info["signals"], "rounds": 0,
                                  "issues": ["gated_skip"], "corrected": False},
                })
                continue

            laws = book.cite(c["text"], refs)
            trace = {"route": route, "rounds": 0, "issues": [], "corrected": False}
            if info:
                trace.update({"reason": info["reason"], "signals": info["signals"]})
                rag_stats[route] = rag_stats.get(route, 0) + 1
                if route == "dense" and not laws:
                    laws = raw_hits.get(i, [])[:3]
            else:
                laws = laws or raw_hits.get(i, [])[:3]

            if critic is not None:
                issues = critic.critique(laws, refs)
                trace["issues"] = issues
                if "weak_support" in issues:
                    rag_stats["weak_support"] += 1
                if issues and "gated_skip" not in issues:
                    laws2, rounds, unresolved = critic.correct(
                        book, c["text"], refs, typed, laws, trace["rounds"])
                    trace["rounds"] = rounds
                    trace["corrected"] = bool(rounds)
                    if rounds:
                        rag_stats["corrected"] += 1
                    if unresolved or not laws2:
                        rag_stats["unresolved"] += 1
                    laws = laws2 or raw_hits.get(i, [])[:3]
            risk_clauses.append({
                "clause_no": c["clause_no"], "text": c["text"], "score": c["score"],
                "risk_types": cnames[:4], "laws": laws, "retrieval": trace,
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
                 "type_rule": "keyword_weighted", "type_rel_threshold": type_rel,
                 "sem_lambda": sem_lambda, "sem_source": sem_source,
                 "self_rag": {"enabled": gate is not None,
                              "gate_mode": ("learned" if gate and gate.clf is not None
                                            else ("rule" if gate else None)),
                              "gate_model": gate.model_path if gate else None,
                              "gate_thr": gate.thr if gate and gate.clf is not None else None,
                              "gate_score_min": gate.score_min if gate else None,
                              "gate_kw_min": gate.kw_min if gate else None,
                              "sim_min": critic.sim_min if critic else None,
                              "max_rounds": critic.max_rounds if critic else None,
                              "stats": rag_stats}},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract-id", default="", help="单个合同 ID")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=0, help="按 split 批量时最多处理多少份")
    parser.add_argument("--weights", default="L1_zh/outputs/nfec_base_lora")
    parser.add_argument("--base-model", default="chinese-roberta-local", help="中文底座目录")
    parser.add_argument("--top-k", type=int, default=3, help="合同级聚合的条款数")
    parser.add_argument("--law-k", type=int, default=5, help="每条风险条款的原始检索条数")
    parser.add_argument("--type-rel", type=float, default=0.35, help="要素相对得分阈值")
    parser.add_argument("--sem-lambda", type=float, default=0.0,
                        help="要素语义证据权重，0 表示只用关键词（旧口径）")
    parser.add_argument("--sem-source", default="criteria", choices=["criteria", "law_refs"],
                        help="语义原型来源：criteria（默认，区分度高）或 law_refs（消融）")
    parser.add_argument("--self-rag", action="store_true", help="启用检索门 + 自我批判 + 纠错重检")
    parser.add_argument("--gate-score-min", type=float, default=0.30, help="规则门分数下限")
    parser.add_argument("--gate-kw-min", type=int, default=1, help="检索门要素关键词数下限")
    parser.add_argument("--gate-model", default="", help="可学习检索门权重（train_gate.py 产物）")
    parser.add_argument("--gate-thr", type=float, default=0.5, help="可学习门跳过阈值")
    parser.add_argument("--sim-min", type=float, default=0.40, help="引用支持度下限")
    parser.add_argument("--max-rounds", type=int, default=2, help="纠错重检最大轮数")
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
    scorer = L1Scorer(args.weights, args.base_model)
    book = LawBook(args.law_k)
    book.bind_types(types)
    gate = RetrieveGate(args.gate_score_min, args.gate_kw_min, thr=args.gate_thr,
                        types=types, model_path=args.gate_model or None) if args.self_rag else None
    critic = SelfRAGCritic(args.sim_min, args.max_rounds) if args.self_rag else None
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for contract in targets:
        report = predict_contract(contract, scorer, book, types, decision, args.top_k,
                                  args.type_rel, gate, critic, args.sem_lambda, args.sem_source)
        path = out_dir / f"{contract['contract_id']}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{contract['contract_id']} -> {report['prediction']['risk_level']} "
              f"score={report['prediction']['risk_score']} types={[t['name'] for t in report['risk_types']]}",
              flush=True)
    print(f"写入 {len(targets)} 份报告到 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
