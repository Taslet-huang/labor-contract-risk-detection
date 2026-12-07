"""候选风险类型检索：把 49 类缩到 Top-N，降低 LLM 的类别选择难度。

做法：把每个风险类型的「ID + 名称 + 判定标准 + 所属大类」编码成向量，
用条款文本检索出最相关的 N 个候选，只把这 N 个喂给 L3。

缓存：L3_llm/outputs/type_emb.npz（taxonomy 内容变化时自动失效）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
CACHE = ROOT / "L3_llm" / "outputs" / "type_emb.npz"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def load_types() -> list[dict]:
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    types = []
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            types.append(
                {
                    "id": rt["id"],
                    "name": rt["name"],
                    "level": rt["level"],
                    "category": cat["id"],
                    "category_name": cat["name"],
                    "doc": f"{rt['id']} {rt['name']}；所属大类：{cat['name']}；判定标准：{rt.get('criteria', '')}",
                }
            )
    return types


class TypeRanker:
    def __init__(self, device: str = "cuda") -> None:
        from sentence_transformers import SentenceTransformer

        self.types = load_types()
        self.model = SentenceTransformer(str(BGE_DIR), device=device)
        self.emb = self._load_or_build()

    def _fingerprint(self) -> str:
        return hashlib.md5(TAXONOMY.read_bytes()).hexdigest()[:12]

    def _load_or_build(self) -> np.ndarray:
        fp = self._fingerprint()
        if CACHE.exists():
            data = np.load(CACHE, allow_pickle=False)
            if str(data["fingerprint"]) == fp:
                return data["emb"]
        emb = self.model.encode(
            [t["doc"] for t in self.types], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, emb=emb, fingerprint=fp)
        return emb

    def candidates(self, text: str, top_n: int = 8) -> list[dict]:
        vec = self.model.encode([QUERY_INSTRUCTION + text], normalize_embeddings=True).astype("float32")
        scores = (self.emb @ vec[0]).astype("float32")
        order = np.argsort(scores)[::-1][:top_n]
        return [self.types[i] for i in order]


def format_type_list(types: list[dict]) -> str:
    return "\n".join(f"{t['id']}: {t['name']}（{t['level']}）" for t in types)
