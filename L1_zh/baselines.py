"""L1 基线对比：TF-IDF、bge 向量 + 逻辑回归，对照中文 RoBERTa + LoRA。

L1 为纯本地层，不调用任何外部 API。
协议与 train_lora.py 一致：
  LODO  在 train 的 8 份真实合同上留一验证，训练集包含全部合成条款
  dev/test 用全部 train 训练后评估

用法：python L1_zh/baselines.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"
OUT_DIR = ROOT / "L1_zh" / "outputs"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def metrics(labels: list[int], preds: list[int]) -> dict:
    return {
        "n": len(labels),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def aggregate(per_doc: list[dict]) -> dict:
    out = {}
    for key in ("precision", "recall", "f1"):
        vals = [m[key] for m in per_doc]
        out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def lodo_lr(train_rows: list[dict], feature_fn, docs: list[str]) -> list[dict]:
    """按文档留一训练逻辑回归。feature_fn(train_texts, val_texts) -> (X_train, X_val)。"""
    folds = []
    for doc in docs:
        tr = [r for r in train_rows if r["doc_id"] != doc]
        va = [r for r in train_rows if r["doc_id"] == doc]
        xtr, xva = feature_fn([r["text"] for r in tr], [r["text"] for r in va])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(xtr, [r["label"] for r in tr])
        m = metrics([r["label"] for r in va], clf.predict(xva).tolist())
        m["doc"] = doc
        folds.append(m)
    return folds


def tfidf_features(xtr_texts, xva_texts):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=200000)
    xtr = vec.fit_transform(xtr_texts)
    xva = vec.transform(xva_texts)
    return xtr, xva


def embed_texts(embedder, texts: list[str], batch: int = 32) -> np.ndarray:
    return embedder.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


def lodo_bge(embedder, train_rows: list[dict], docs: list[str]) -> list[dict]:
    emb = embed_texts(embedder, [r["text"] for r in train_rows])
    folds = []
    for doc in docs:
        tr_idx = [i for i, r in enumerate(train_rows) if r["doc_id"] != doc]
        va_idx = [i for i, r in enumerate(train_rows) if r["doc_id"] == doc]
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(emb[tr_idx], [train_rows[i]["label"] for i in tr_idx])
        preds = clf.predict(emb[va_idx]).tolist()
        m = metrics([train_rows[i]["label"] for i in va_idx], preds)
        m["doc"] = doc
        folds.append(m)
    return folds


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(DATA_DIR / "train.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "dev.jsonl")
    test_rows = read_jsonl(DATA_DIR / "test.jsonl")
    real_train = [r for r in train_rows if r.get("origin") == "llm_annotated"]
    docs = sorted({r["doc_id"] for r in real_train})
    print(f"lodo docs={len(docs)} real={len(real_train)} train_total={len(train_rows)}", flush=True)

    report: dict = {"lodo_docs": docs, "note": "L1 基线对比；不含任何外部 API 调用"}

    # B0 永远判风险
    b0 = []
    for doc in docs:
        va = [r for r in real_train if r["doc_id"] == doc]
        m = metrics([r["label"] for r in va], [1] * len(va))
        m["doc"] = doc
        b0.append(m)
    report["B0_always_risk"] = {"folds": b0, "summary": aggregate(b0)}

    # B1a TF-IDF
    b1a = lodo_lr(train_rows, tfidf_features, docs)
    report["B1a_tfidf_lr"] = {"folds": b1a, "summary": aggregate(b1a)}
    print("B1a done", flush=True)

    # B1b bge
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(str(BGE_DIR), device="cuda")
    b1b = lodo_bge(embedder, train_rows, docs)
    report["B1b_bge_lr"] = {"folds": b1b, "summary": aggregate(b1b)}
    print("B1b done", flush=True)

    # dev/test 评估（用全量 train 训练）
    def fit_predict_full(feature_fn):
        xtr, xdev = feature_fn([r["text"] for r in train_rows], [r["text"] for r in dev_rows])
        _, xte = feature_fn([r["text"] for r in train_rows], [r["text"] for r in test_rows])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
        clf.fit(xtr, [r["label"] for r in train_rows])
        return metrics([r["label"] for r in dev_rows], clf.predict(xdev).tolist()), metrics(
            [r["label"] for r in test_rows], clf.predict(xte).tolist()
        )

    dev_tfidf, test_tfidf = fit_predict_full(tfidf_features)
    report["B1a_tfidf_lr"].update({"dev": dev_tfidf, "test": test_tfidf})

    emb_train = embed_texts(embedder, [r["text"] for r in train_rows])
    emb_dev = embed_texts(embedder, [r["text"] for r in dev_rows])
    emb_test = embed_texts(embedder, [r["text"] for r in test_rows])
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(emb_train, [r["label"] for r in train_rows])
    report["B1b_bge_lr"].update(
        {
            "dev": metrics([r["label"] for r in dev_rows], clf.predict(emb_dev).tolist()),
            "test": metrics([r["label"] for r in test_rows], clf.predict(emb_test).tolist()),
        }
    )

    # B3 LoRA 结果引用（同一切分，来自 train_lora.py）
    lora_path = OUT_DIR / "eval_report.json"
    if lora_path.exists():
        lora = json.load(open(lora_path, encoding="utf-8"))
        report["B3_lora_chinese_roberta"] = {
            "summary": {
                k: {"mean": v["mean"], "std": v["std"]}
                for k, v in lora["cv"]["summary"].items()
                if k in {"precision", "recall", "f1"}
            },
            "dev": lora["final"]["dev"],
            "test": lora["final"]["test"],
        }

    with open(OUT_DIR / "baselines_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== LODO 对比（均值±标准差）===", flush=True)
    for name, label in [
        ("B0_always_risk", "B0 永远判风险"),
        ("B1a_tfidf_lr", "B1a TF-IDF + LR"),
        ("B1b_bge_lr", "B1b bge + LR"),
        ("B3_lora_chinese_roberta", "B3 中文 RoBERTa + LoRA"),
    ]:
        if name not in report:
            continue
        s = report[name]["summary"]
        print(
            f"{label:26s} F1 {s['f1']['mean']:.3f}±{s['f1']['std']:.3f}  "
            f"P {s['precision']['mean']:.3f}  R {s['recall']['mean']:.3f}",
            flush=True,
        )
    print(f"\nreport -> {OUT_DIR / 'baselines_report.json'}", flush=True)


if __name__ == "__main__":
    main()
