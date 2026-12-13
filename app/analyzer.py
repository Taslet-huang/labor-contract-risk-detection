"""把 L1–L4 串联成一个可复用的分析器，供 Web 服务调用。

不调用任何外部 API；模型只在首次请求时加载（约数秒），之后常驻内存。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("L3_local", "L4_verify", "L2_law"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import L1Scorer, LawBook, load_taxonomy, predict_contract  # noqa: E402
from law_ref import ref_matches_chunk  # noqa: E402
from textprep import normalize_contract_text  # noqa: E402
from verify_nfec import load_corpus, load_type_index, verify_report  # noqa: E402

WEIGHTS = ROOT / "L1_zh" / "outputs" / "nfec_base_lora"
SEM_LAMBDA = 0.1  # criteria 语义要素，dev/test 验证过的最佳可用配置
SEM_SOURCE = "criteria"
MAX_LAWS = 2  # 每条条款最多展示 2 条引用（实测余弦相似度区分度弱，靠数量降噪）


def refine_clause_laws(clause: dict, type_index: dict) -> list[dict]:
    """展示层降噪：只保留该条款所属要素 law_refs 内的引用，并限制条数。

    条款没有归属要素时，引用来自全池兜底，无法按要素裁剪，保留前 MAX_LAWS 条，
    由前端标注「未归入要素，仅供参考」。L3 的离线评测不经过这里，指标不受影响。
    """
    pool = {r for name in clause.get("risk_types", [])
            for r in type_index.get(name, {}).get("law_refs", [])}
    laws = clause.get("laws", [])
    if pool:
        laws = [law for law in laws if any(ref_matches_chunk(r, law["text"]) for r in pool)]
    return laws[:MAX_LAWS]


class Analyzer:
    def __init__(self) -> None:
        self.types, self.decision = load_taxonomy()
        self.type_index = load_type_index()
        self.corpus = set(load_corpus())
        self.scorer = L1Scorer(WEIGHTS)
        self.book = LawBook(law_k=5)
        self.book.bind_types(self.types)
        self.lock = threading.Lock()  # 模型非线程安全，串行推理
        self.n_analyzed = 0

    def analyze(self, text: str) -> dict:
        prepared = normalize_contract_text(text)
        if not prepared:
            raise ValueError("contract text is empty")
        contract = {"contract_id": "upload", "full_text": prepared, "title": "上传合同"}
        t0 = time.time()
        with self.lock:
            report = predict_contract(
                contract, self.scorer, self.book, self.types, self.decision,
                top_k=3, sem_lambda=SEM_LAMBDA, sem_source=SEM_SOURCE,
            )
            report = dict(report, risk_clauses=[
                dict(c, laws=refine_clause_laws(c, self.type_index))
                for c in report["risk_clauses"]
            ])
            audit = verify_report(report, contract, self.type_index, self.corpus)
        self.n_analyzed += 1

        risk_clauses = [{
            "clause_no": c["clause_no"],
            "text": c["text"],
            "score": c["score"],
            "risk_types": c.get("risk_types", []),
            "laws": [{"ref": law["ref"], "law": law["law"], "text": law["text"],
                      "score": law["score"]} for law in c.get("laws", [])],
        } for c in report["risk_clauses"]]

        return {
            "elapsed": round(time.time() - t0, 2),
            "clause_count": report["clause_count"],
            "prediction": {
                "risk_level": report["prediction"]["risk_level"],
                "has_risk": report["prediction"]["has_risk"],
                "risk_score": report["prediction"]["risk_score"],
                "dominant_types": report["prediction"]["dominant_types"],
            },
            "risk_types": [{
                "id": t["id"], "name": t["name"], "score": t["score"],
                "clauses": t["clauses"], "law_refs": t["law_refs"],
            } for t in report["risk_types"]],
            "risk_clauses": risk_clauses,
            "audit": {
                "status": audit["status"],
                "global_issues": audit["global_issues"],
                "citations": audit["citations"],
                "clause_issues": [c for c in audit["clauses"] if c["issues"]],
            },
            "meta": {"pipeline": "L1→L3→L4", "model": "chinese-roberta + LoRA",
                     "retriever": "bge-small-zh + faiss", "sem_lambda": SEM_LAMBDA},
        }


_analyzer: Analyzer | None = None
_init_lock = threading.Lock()


def get_analyzer() -> Analyzer:
    """惰性单例；并发首次请求只加载一次模型。"""
    global _analyzer
    if _analyzer is None:
        with _init_lock:
            if _analyzer is None:
                _analyzer = Analyzer()
    return _analyzer


def is_ready() -> bool:
    return _analyzer is not None
