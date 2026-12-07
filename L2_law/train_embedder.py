"""L2 检索层微调：用「条款-法条」对继续训练 bge-small-zh-v1.5。

数据来源：L4_verify/gen_pairs.py 产出的 nli_pairs_{tag}.jsonl
  - gold_positive（风险条款 + 金标类型的 law_refs）→ 正例，与 eval_retrieval 的命中口径一致
  - hard_negative（同大类其他类型的 law_refs，且 LLM 判定 violates=0）→ 难负例
  - violates=1 的 hard_negative 不参与，避免把真依据当负例
  - 只用 split=train（含合成条款），dev 选轮、test 只报一次

训练方式：MultipleNegativesRankingLoss，batch 内其余法条自动成为负例；
每条训练条款每个 epoch 只出现一次，避免同一条款的多个正例互相成为负例。

评测：与 L2_law/eval_retrieval.py 完全一致的 hit@3 / hit@5（法名+条号都命中才算命中）。

用法：
  python L2_law/train_embedder.py
  python L2_law/train_embedder.py --epochs 8 --batch-size 16 --lr 3e-5
  python L2_law/train_embedder.py --export-index      # 额外导出微调后的 faiss 索引
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "L3_llm"))

from eval_retrieval import chunk_key, load_refs, name_match  # noqa: E402

PAIRS = ROOT / "L4_verify" / "data" / "nli_pairs_deepseek.jsonl"
LAW_CHUNKS = ROOT / "law_chunks.txt"
DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"
BGE_DIR = ROOT / "L1_zh" / "models" / "bge-small-zh-v1.5"
OUT_DIR = HERE / "models" / "bge-small-zh-legal-ft"
REPORT = HERE / "outputs" / "retrieval_ft_report.json"
INDEX_FT = HERE / "index_ft"

QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_eval_rows() -> list[dict]:
    """与 eval_retrieval.load_rows 同口径，额外保留 split 以便分折报告。"""
    rows = []
    for split in ("train", "dev", "test"):
        for row in read_jsonl(DATA_DIR / f"{split}.jsonl"):
            if row.get("origin") in (None, "llm_annotated"):
                rows.append({**row, "split": split})
    return rows


def build_examples(pairs: list[dict], seed: int):
    """train 上构造 (anchor, positive, negative) 三元组，返回 InputExample 列表与「每条款一条」的分组。"""
    from sentence_transformers import InputExample

    pos: dict[str, list[dict]] = defaultdict(list)
    neg: dict[str, list[dict]] = defaultdict(list)
    clause_text: dict[str, str] = {}
    for p in pairs:
        if p.get("split") != "train":
            continue
        cid = p["clause_id"]
        clause_text[cid] = p["clause_text"]
        if p["pair_source"] == "gold_positive":
            pos[cid].append(p)
        elif p["pair_source"] == "hard_negative" and int(p.get("violates", 0)) == 0:
            neg[cid].append(p)

    rng = random.Random(seed)
    examples: list = []
    by_clause: dict[str, list[int]] = defaultdict(list)
    for cid, items in pos.items():
        seen: set[str] = set()
        for item in items:
            if item["law_text"] in seen:
                continue
            seen.add(item["law_text"])
            texts = [QUERY_INSTRUCTION + clause_text[cid], item["law_text"]]
            candidates = [n["law_text"] for n in neg.get(cid, []) if n["law_text"] != item["law_text"]]
            if candidates:
                texts.append(rng.choice(candidates))
            by_clause[cid].append(len(examples))
            examples.append(InputExample(texts=texts))
    return examples, dict(by_clause)


class OnePerClauseSampler(torch.utils.data.Sampler):
    """每个 epoch 内每条条款只取一个正例，避免同条款多个正例互相被当成负例。"""

    def __init__(self, by_clause: dict[str, list[int]], seed: int = 0) -> None:
        self.groups = list(by_clause.values())
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 97)
        groups = list(self.groups)
        rng.shuffle(groups)
        for idxs in groups:
            yield rng.choice(idxs)

    def __len__(self) -> int:
        return len(self.groups)


class IndexRetriever:
    """内存索引，检索行为与 L3_llm/l3_pipeline.LawRetriever 保持一致（查询加指令前缀）。"""

    def __init__(self, model, corpus: list[str]) -> None:
        import faiss

        self.model = model
        self.corpus = corpus
        vecs = model.encode(corpus, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search(self, text: str, k: int) -> list[dict]:
        vec = self.model.encode([QUERY_INSTRUCTION + text], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(vec, k)
        out = []
        for score, idx in zip(scores[0], ids[0]):
            idx = int(idx)
            if idx == -1 or idx >= len(self.corpus):
                continue
            out.append({"score": float(score), "text": self.corpus[idx]})
        return out


def hit_metrics(retriever, rows: list[dict], refs: dict) -> dict:
    """与 eval_retrieval.evaluate 相同的命中判定，额外返回命中条数便于看小样本。

    dev 只有 13 条风险条款，hit@3 只能以 7.7 点为步长跳变，无法区分轮次；
    因此同时记录 hit@1 与 MRR，作为选轮的细粒度信号（仍只用 dev）。
    """
    stats = {1: [0, 0], 3: [0, 0], 5: [0, 0]}
    rr = 0.0
    for r in rows:
        if int(r["label"]) != 1:
            continue
        gold = refs.get(r.get("risk_type", ""), [])
        if not gold:
            continue
        hits = [chunk_key(item["text"]) for item in retriever.search(r["text"], 5)]
        for k in stats:
            stats[k][1] += 1
            ok = any(h and name_match(law, h[0]) and num == h[1] for law, num in gold for h in hits[:k])
            stats[k][0] += int(ok)
        for rank, h in enumerate(hits, start=1):
            if h and any(name_match(law, h[0]) and num == h[1] for law, num in gold):
                rr += 1 / rank
                break
    n = stats[3][1]
    if not n:
        return {"n": 0, "hit@1": None, "hit@3": None, "hit@5": None,
                "hits@3": 0, "hits@5": 0, "mrr": None}
    return {
        "n": n,
        "hit@1": round(stats[1][0] / n, 4),
        "hit@3": round(stats[3][0] / n, 4),
        "hit@5": round(stats[5][0] / n, 4),
        "hits@3": stats[3][0],
        "hits@5": stats[5][0],
        "mrr": round(rr / n, 4),
    }


def eval_all(model, corpus: list[str], rows: list[dict], refs: dict) -> dict:
    retriever = IndexRetriever(model, corpus)
    splits = {name: hit_metrics(retriever, [r for r in rows if r["split"] == name], refs)
              for name in ("train", "dev", "test")}
    clean = [r for r in rows if r["split"] in ("dev", "test")]
    splits["dev+test"] = hit_metrics(retriever, clean, refs)
    splits["all"] = hit_metrics(retriever, rows, refs)
    return splits


def rel(path: str | Path) -> str:
    """报告里尽量写相对工作区的路径，绝对路径直接原样返回。"""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_seed(pairs: list[dict], rows: list[dict], refs: dict, corpus: list[str], args, seed: int) -> dict:
    """单 seed：训练若干轮，用 dev MRR 选轮，返回该 seed 的最优轮与全量指标。"""
    import shutil

    from sentence_transformers import SentenceTransformer
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from torch.utils.data import DataLoader

    set_seed(seed)
    examples, by_clause = build_examples(pairs, seed)
    n_neg = sum(1 for e in examples if len(e.texts) > 2)
    model = SentenceTransformer(str(BGE_DIR), device=args.device)
    model.max_seq_length = args.max_seq_length
    loss = MultipleNegativesRankingLoss(model)
    sampler = OnePerClauseSampler(by_clause, seed=seed)
    ckpt = Path(args.out).parent / f"_seed{seed}"
    steps = max(1, len(by_clause) // args.batch_size)
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        loader = DataLoader(examples, batch_size=args.batch_size, sampler=sampler)
        model.fit(
            train_objectives=[(loader, loss)],
            epochs=1,
            warmup_steps=max(1, int(steps * args.warmup_ratio)),
            optimizer_params={"lr": args.lr},
            show_progress_bar=False,
        )
        dev = eval_all(model, corpus, rows, refs)["dev"]
        history.append({"epoch": epoch, "dev": dev})
        print(
            f"  seed {seed} epoch {epoch}: dev hit@3 {dev['hit@3']} hit@5 {dev['hit@5']} mrr {dev['mrr']}",
            flush=True,
        )
        # 选轮只用 dev：先看 MRR（13 条 dev 上 hit@k 太粗），再看 hit@5
        key = (dev["mrr"] or 0, dev["hit@5"] or 0)
        if best is None or key > best[0]:
            best = (key, epoch)
            shutil.rmtree(ckpt, ignore_errors=True)
            model.save(str(ckpt))

    final = SentenceTransformer(str(ckpt), device=args.device)
    final.max_seq_length = args.max_seq_length
    return {
        "seed": seed,
        "examples": len(examples),
        "clauses": len(by_clause),
        "with_hard_negative": n_neg,
        "best_epoch": best[1],
        "dev_mrr": best[0][0],
        "history": history,
        "metrics": eval_all(final, corpus, rows, refs),
        "ckpt": str(ckpt),
    }


def aggregate(per_seed: list[dict], baseline: dict) -> dict:
    """跨 seed 汇总：mean / std / 各 seed 原始值。"""
    out: dict = {}
    for name in baseline:
        entry: dict = {"n": baseline[name]["n"]}
        for metric in ("hit@1", "hit@3", "hit@5", "mrr"):
            vals = [p["metrics"][name][metric] or 0.0 for p in per_seed]
            entry[metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "values": [round(v, 4) for v in vals],
            }
        out[name] = entry
    return out


def export_index(model) -> str:
    """用给定模型对 law_chunks.txt 重建 faiss 索引，写到 L2_law/index_ft/（不覆盖生产索引）。"""
    import faiss

    corpus = [line.strip() for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    INDEX_FT.mkdir(parents=True, exist_ok=True)
    vecs = model.encode(corpus, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out_index = INDEX_FT / "law_faiss.index"
    out_index.write_bytes(faiss.serialize_index(index).tobytes())
    print(f"索引 -> {out_index}（{index.ntotal} 向量）", flush=True)
    return rel(out_index)


def main() -> None:
    parser = argparse.ArgumentParser(description="用条款-法条对微调 bge-small-zh-v1.5")
    parser.add_argument("--pairs", default=str(PAIRS))
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--report", default=str(REPORT))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seq-length", type=int, default=512, help="与生产检索保持一致，避免语料向量口径不同")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", default="42", help="逗号分隔的随机种子；多 seed 训练数据量只有 122 条条款，单 seed 结果不可靠")
    parser.add_argument("--export-index", action="store_true", help="导出微调后的 faiss 索引到 L2_law/index_ft/")
    parser.add_argument("--export-only", action="store_true", help="不训练，只用 --out 已有模型重建索引")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    if args.export_only:
        model = SentenceTransformer(args.out, device=args.device)
        model.max_seq_length = args.max_seq_length
        index_path = export_index(model)
        report_path = Path(args.report)
        if report_path.exists():  # 把产物路径回写到已有报告，便于追溯
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["index_ft"] = index_path
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    pairs = read_jsonl(Path(args.pairs))
    rows = load_eval_rows()
    refs = load_refs()
    corpus = [line.strip() for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]

    base = SentenceTransformer(str(BGE_DIR), device=args.device)
    base.max_seq_length = args.max_seq_length
    baseline = eval_all(base, corpus, rows, refs)
    print(
        f"评测真实条款 {len(rows)} 条，语料 {len(corpus)} 条；baseline "
        + "  ".join(f"{k}:{v['hit@3']}/{v['hit@5']}" for k, v in baseline.items()),
        flush=True,
    )

    per_seed = []
    for seed in seeds:
        print(f"\n--- seed {seed} ---", flush=True)
        result = train_one_seed(pairs, rows, refs, corpus, args, seed)
        per_seed.append(result)
        dev, test = result["metrics"]["dev"], result["metrics"]["test"]
        print(
            f"seed {seed}: 最优轮 {result['best_epoch']}，dev {dev['hit@3']}/{dev['hit@5']}，"
            f"test {test['hit@3']}/{test['hit@5']}",
            flush=True,
        )

    agg = aggregate(per_seed, baseline)
    best_seed = max(per_seed, key=lambda p: (p["dev_mrr"] or 0, p["metrics"]["dev"]["hit@5"] or 0))
    best_model = SentenceTransformer(best_seed["ckpt"], device=args.device)
    best_model.max_seq_length = args.max_seq_length
    Path(args.out).mkdir(parents=True, exist_ok=True)
    best_model.save(args.out)

    delta = {
        name: round(agg[name]["hit@3"]["mean"] - (baseline[name]["hit@3"] or 0), 4) for name in baseline
    }
    delta5 = {
        name: round(agg[name]["hit@5"]["mean"] - (baseline[name]["hit@5"] or 0), 4) for name in baseline
    }
    report = {
        "pairs": rel(args.pairs),
        "train": {
            "examples": per_seed[0]["examples"],
            "clauses": per_seed[0]["clauses"],
            "with_hard_negative": per_seed[0]["with_hard_negative"],
        },
        "config": {k: v for k, v in vars(args).items() if k not in ("pairs", "out", "report")},
        "baseline": baseline,
        "per_seed": per_seed,
        "aggregate": agg,
        "delta_hit3": delta,
        "delta_hit5": delta5,
        "best_seed": best_seed["seed"],
        "model_dir": rel(args.out),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.export_index:
        report["index_ft"] = export_index(best_model)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== 检索微调对比（{len(seeds)} seed 均值 ± 标准差，n 为风险条款数）===")
    print(f"{'split':10s} {'baseline':>14s} {'finetuned':>20s} {'Δhit@3':>9s} {'Δhit@5':>9s}")
    for name in ("train", "dev", "test", "dev+test", "all"):
        b = baseline[name]
        a = agg[name]
        ft3 = f"{a['hit@3']['mean']:.3f}±{a['hit@3']['std']:.3f}"
        ft5 = f"{a['hit@5']['mean']:.3f}±{a['hit@5']['std']:.3f}"
        print(
            f"{name:10s} {str(b['hit@3'])+'/'+str(b['hit@5']):>14s} "
            f"{ft3 + '/' + ft5:>20s} {delta[name]:>+9.3f} {delta5[name]:>+9.3f}  n={b['n']}",
            flush=True,
        )
    print(f"\n用于部署的 seed={best_seed['seed']}（dev MRR {best_seed['dev_mrr']:.4f}），模型 -> {args.out}")
    print(f"报告 -> {report_path}")


if __name__ == "__main__":
    main()
