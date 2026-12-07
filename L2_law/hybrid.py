"""L2 混合检索：BM25 + 稠密向量（RRF 融合）+ cross-encoder 重排。

- dense：bge-small-zh-v1.5 + faiss（原方案）
- hybrid：BM25 与 dense 各取 recall 条，按 RRF 融合
- hybrid_rerank：融合后的 fuse 条再经 bge-reranker-base 精排，取 top-k

对外接口与 `L3_llm.l3_pipeline.LawRetriever` 一致：`search(text, k)`。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAW_CHUNKS = ROOT / "law_chunks.txt"
LAW_INDEX = ROOT / "law_faiss.index"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
RERANKER_DIR = Path(__file__).resolve().parent / "models"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
RRF_K = 60

_PUNCT = re.compile(r"[\s，。、；：？！“”‘’（）《》〈〉,.;:?!()\[\]{}<>\"'`~@#$%^&*_+=|\\/-]+")


def tokenize(text: str) -> list[str]:
    import jieba

    text = _PUNCT.sub(" ", text)
    return [t for t in jieba.lcut(text) if len(t.strip()) > 0]


def _find_reranker_dir() -> Path | None:
    if not RERANKER_DIR.exists():
        return None
    for cfg in RERANKER_DIR.rglob("config.json"):
        return cfg.parent
    return None


class HybridRetriever:
    def __init__(self, mode: str = "hybrid_rerank", device: str = "cuda") -> None:
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        if mode not in {"hybrid", "hybrid_rerank"}:
            raise ValueError(f"未知模式: {mode}")
        self.mode = mode
        self.chunks = [l.strip() for l in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.index = faiss.deserialize_index(np.frombuffer(LAW_INDEX.read_bytes(), dtype="uint8"))
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(f"索引与语料不一致: {self.index.ntotal} vs {len(self.chunks)}")
        self.embedder = SentenceTransformer(str(BGE_DIR), device=device)
        self.bm25 = BM25Okapi([tokenize(c) for c in self.chunks])

        self.reranker = None
        if mode == "hybrid_rerank":
            path = _find_reranker_dir()
            if path is None:
                raise RuntimeError("未找到 bge-reranker-base，请先下载到 L2_law/models/")
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(str(path), max_length=512, device=device)

    def _dense(self, query: str, topn: int) -> list[int]:
        vec = self.embedder.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True)
        vec = np.asarray(vec, dtype="float32")
        _, idx = self.index.search(vec, topn)
        return [int(i) for i in idx[0] if i >= 0]

    def _sparse(self, query: str, topn: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:topn]]

    def search(self, query: str, k: int = 3, recall: int = 30, fuse: int = 12) -> list[dict]:
        dense = self._dense(query, recall)
        sparse = self._sparse(query, recall)

        rrf: dict[int, float] = {}
        for ranking in (dense, sparse):
            for rank, idx in enumerate(ranking):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        cand = sorted(rrf, key=rrf.get, reverse=True)[: max(fuse, k)]

        if self.reranker is not None:
            pairs = [(query, self.chunks[i]) for i in cand]
            scores = self.reranker.predict(pairs)
            order = np.argsort(scores)[::-1][:k]
            return [
                {"chunk_id": cand[j], "text": self.chunks[cand[j]], "score": float(scores[j])}
                for j in order
            ]
        return [
            {"chunk_id": i, "text": self.chunks[i], "score": float(rrf[i])}
            for i in cand[:k]
        ]
