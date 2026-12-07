"""L4 训练数据生成：条款-法条-是否违规 三元组。

做法：
  1. 从真实标注条款（train 真实部分 + dev + test，共 125 条）取条款；
  2. 按条款金标类型构造候选法条对：
       - gold_positive：风险条款 + 该类型的 law_refs（直接违法条款与责任条款都算依据）
       - hard_negative：风险条款 + 同大类其他类型的 law_refs
       - random_negative：无风险条款 + 随机 law_refs
  3. 每条（条款, 法条）交给 LLM 判断“该法条能否作为认定该条款违法的依据”，
     输出 1=违规 / 0=不违规，并附理由；
  4. 写 jsonl + 统计 json，支持断点续跑（按 pair_id 跳过已完成样本）。

用法：
  python L4_verify/gen_pairs.py --provider deepseek --workers 8
  python L4_verify/gen_pairs.py --limit 10 --neg-per-clause 1   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_llm"))

from client import chat_json, config  # noqa: E402
from l3_pipeline import ARTICLE_RE, _cn2int  # noqa: E402

DATA_DIR = ROOT / "chinese_dataset_setup" / "data" / "final"
LAW_CHUNKS = ROOT / "law_chunks.txt"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
OUT_DIR = Path(__file__).resolve().parent / "data"

# 只认“《法名》第X条 正文”这种完整条目；语料里还有大量“第四十条第一项规定……”的交叉引用碎片
FULL_ARTICLE_RE = re.compile(r"^《([^》]+)》第([一二三四五六七八九十百千零〇0-9]+)条\s+(\S.*)$")

SYSTEM_PROMPT = """你是中国劳动合同法律审查专家。给定一个劳动合同条款和一条具体法条，判断该法条能否作为认定该条款违法的依据。
判定规则：
1. 只依据给出的这一条法条判断，不要引入其他法条。
2. 条款直接违反该条的强制性规定，或该条是此类违法情形的法定责任/处罚依据（如未签书面合同对应二倍工资），都算“可作依据”，输出 1。
3. 法条与条款无关、条款不违反该条，或该条只是任意性/倡导性规定，输出 0。
4. reason 用不超过 80 字说明判断要点，必须点出条款与法条的对应关系。
只输出 JSON，不要输出其他内容。"""


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_clauses(include_synthetic: bool = False) -> list[dict]:
    """标注条款，沿用原 split（按 doc_id 切分，无合同重叠）。

    include_synthetic=True 时只把 train 中的合成条款（origin=llm_augmented）纳入，
    dev/test 始终只用真实合同。
    """
    rows = []
    for split in ("train", "dev", "test"):
        for row in read_jsonl(DATA_DIR / f"{split}.jsonl"):
            origin = row.get("origin")
            real = origin in (None, "llm_annotated")
            if not real and not (include_synthetic and split == "train"):
                continue
            rows.append({**row, "split": split})
    return rows


def load_law_pool() -> dict[tuple[str, int], dict]:
    """从语料取完整法条：按 (法名, 条号) 去重，同一条只留最长版本。"""
    pool: dict[tuple[str, int], dict] = {}
    for line in LAW_CHUNKS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = FULL_ARTICLE_RE.match(line)
        # 只认条号后带空格的正文起始行；再排除正文过短的残句
        if not m or len(m.group(3)) < 25:
            continue
        law_name, num = m.group(1), _cn2int(m.group(2))
        key = (law_name, num)
        if key not in pool or len(line) > len(pool[key]["law_text"]):
            pool[key] = {
                "law_name": law_name,
                "article_no": num,
                "article_label": f"第{num}条",
                "law_text": line,
                "key": f"{law_name}第{num}条",
            }
    return pool


def build_law_catalog(pool: dict[tuple[str, int], dict]) -> tuple[dict, int, int]:
    """taxonomy 的 law_refs -> 完整法条；返回 catalog、解析成功数、总引用数。"""
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    catalog: dict[str, list[dict]] = {}
    resolved = total = 0
    for cat in tax["categories"]:
        for rt in cat["risk_types"]:
            items: list[dict] = []
            for ref in rt.get("law_refs", []):
                m = ARTICLE_RE.search(ref)
                if not m:
                    continue
                total += 1
                num = _cn2int(m.group(0)[1:-1])
                law = ref[: m.start()].strip() or "劳动合同法"
                # 法名允许简写（如 taxonomy 的「司法解释一」对应语料的「劳动争议司法解释一」）
                matches = [v for (name, n), v in pool.items() if n == num and (law in name or name in law)]
                if not matches:
                    continue
                best = max(matches, key=lambda x: len(x["law_text"]))
                items.append({**best, "category": cat["id"]})
                resolved += 1
            catalog[rt["id"]] = _dedupe(items)
    return catalog, resolved, total


def _dedupe(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for item in items:
        if item["key"] in seen:
            continue
        seen.add(item["key"])
        out.append(item)
    return out


def pick_pairs(row: dict, catalog: dict, rng: random.Random, neg_per_clause: int, max_pos: int) -> list[dict]:
    """为单条条款构造正/负候选法条对。"""
    gold_type = row.get("risk_type", "NONE")
    gold_items = catalog.get(gold_type) or []
    positives = gold_items if int(row["label"]) == 1 else []
    pos_keys = {p["key"] for p in positives}
    gold_cat = gold_items[0]["category"] if gold_items else ""
    pairs = [
        {**p, "pair_source": "gold_positive"}
        for p in positives[:max_pos]
    ]

    # 负例池：排除金标类型法条；优先同大类，其次全量
    same_cat, other_cat = [], []
    for type_id, items in catalog.items():
        if type_id == gold_type:
            continue
        bucket = same_cat if (items and items[0]["category"] == gold_cat) else other_cat
        bucket.extend(items)
    pool = _dedupe([i for i in same_cat + other_cat if i["key"] not in pos_keys])

    if int(row["label"]) == 1:
        # 风险条款的负例是“同类但不同风险类型”的干扰法条
        negatives = rng.sample(pool, min(neg_per_clause, len(pool)))
        source = "hard_negative"
    else:
        # 无风险条款配随机法条，作为容易负例
        negatives = rng.sample(pool, min(neg_per_clause, len(pool)))
        source = "random_negative"

    pairs.extend({**n, "pair_source": source} for n in negatives)
    return _dedupe(pairs)


def build_messages(clause: str, law: dict) -> list[dict]:
    user = (
        f"【条款】\n{clause}\n\n"
        f"【法条】\n《{law['law_name']}》{law['article_label']} {law['law_text']}\n\n"
        '输出格式：{"violates":0或1,"reason":"...","confidence":0.8}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def judge_pair(pair: dict, provider: str) -> dict:
    """调用 LLM 判定单条（条款, 法条）是否构成违规依据。"""
    started = time.time()
    error = ""
    obj: dict = {}
    for max_tokens in (1200, 1800):
        try:
            obj = chat_json(build_messages(pair["clause_text"], pair), max_tokens=max_tokens,
                            temperature=0.0, provider=provider)
            error = ""
            break
        except Exception as exc:  # JSON 截断或网络异常，放宽输出上限再试一次
            error = f"{type(exc).__name__}: {str(exc)[:120]}"
            obj = {}

    raw = obj.get("violates", 0)
    if isinstance(raw, str):
        violates = 1 if raw.strip().lower() in {"1", "true", "yes", "是"} else 0
    else:
        violates = int(bool(raw))
    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        **pair,
        "violates": violates,
        "reason": str(obj.get("reason") or "")[:300],
        "confidence": min(1.0, max(0.0, confidence)),
        "json_valid": bool(obj),
        "error": error,
        "latency_s": round(time.time() - started, 2),
    }


def summarize(rows: list[dict]) -> dict:
    def rate(subset: list[dict]) -> float | None:
        return round(sum(r["violates"] for r in subset) / len(subset), 4) if subset else None

    by_source = {}
    for src in ("gold_positive", "hard_negative", "random_negative"):
        subset = [r for r in rows if r["pair_source"] == src]
        by_source[src] = {"n": len(subset), "violation_rate": rate(subset)}
    return {
        "n": len(rows),
        "violations": sum(r["violates"] for r in rows),
        "violation_rate": rate(rows),
        "json_valid_rate": round(sum(r["json_valid"] for r in rows) / len(rows), 4) if rows else None,
        "by_source": by_source,
        "by_split": {
            s: {"n": len([r for r in rows if r["split"] == s]),
                "violation_rate": rate([r for r in rows if r["split"] == s])}
            for s in ("train", "dev", "test")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 条款-法条-是否违规 数据")
    parser.add_argument("--provider", default="deepseek", choices=["deepseek", "mimo", "qwen"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条条款")
    parser.add_argument("--neg-per-clause", type=int, default=2, help="每条条款构造的负例数")
    parser.add_argument("--max-pos", type=int, default=3, help="每条风险条款最多取的正例法条数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-synthetic", action="store_true", help="把 train 中 901 条合成条款也纳入 pair 生成")
    parser.add_argument("--tag", default="", help="输出文件后缀，默认取 provider")
    args = parser.parse_args()

    tag = args.tag or args.provider
    cfg = config(args.provider)
    rows = load_clauses(args.include_synthetic)
    if args.limit:
        rows = rows[: args.limit]
    pool = load_law_pool()
    catalog, resolved, total_refs = build_law_catalog(pool)

    rng = random.Random(args.seed)
    pairs: list[dict] = []
    for row in rows:
        for item in pick_pairs(row, catalog, rng, args.neg_per_clause, args.max_pos):
            pair_id = f"{row['clause_id']}|{item['key']}"
            pairs.append(
                {
                    "pair_id": pair_id,
                    "clause_id": row["clause_id"],
                    "doc_id": row["doc_id"],
                    "split": row["split"],
                    "clause_text": row["text"],
                    "clause_label": int(row["label"]),
                    "clause_type": row.get("risk_type", "NONE"),
                    "law_name": item["law_name"],
                    "article_no": item["article_no"],
                    "article_label": item["article_label"],
                    "law_text": item["law_text"],
                    "pair_source": item["pair_source"],
                }
            )
    # 同一 pair 可能被多条条款命中，按 pair_id 去重
    pairs = list({p["pair_id"]: p for p in pairs}.values())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / f"nli_pairs_{tag}.jsonl"
    done_ids: set[str] = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["pair_id"])
        print(f"断点续跑：已有 {len(done_ids)} 条，跳过", flush=True)

    todo = [p for p in pairs if p["pair_id"] not in done_ids]
    n_syn = sum(1 for r in rows if r.get("origin") == "llm_augmented")
    print(
        f"provider={cfg['provider']} model={cfg['model']} 条款={len(rows)}"
        f"（真实 {len(rows) - n_syn} / 合成 {n_syn}）"
        f" 完整法条={len(pool)} law_refs 解析 {resolved}/{total_refs} "
        f"候选对={len(pairs)} 待跑={len(todo)}",
        flush=True,
    )

    lock = threading.Lock()
    with open(out_jsonl, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(judge_pair, p, args.provider): p["pair_id"] for p in todo}
        done = 0
        for future in as_completed(futures):
            result = future.result()
            with lock:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
            done += 1
            if done % 20 == 0 or done == len(todo):
                print(f"{done}/{len(todo)}", flush=True)

    results = read_jsonl(out_jsonl)
    results.sort(key=lambda r: (r["split"], r["clause_id"], r["pair_source"], r["law_name"], r["article_no"]))
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8"
    )

    stats = {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "seed": args.seed,
        "neg_per_clause": args.neg_per_clause,
        "law_pool_size": len(pool),
        "law_refs_resolved": resolved,
        "law_refs_total": total_refs,
        **summarize(results),
    }
    stats_path = OUT_DIR / f"nli_pairs_{tag}_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== 条款-法条-是否违规 数据（{stats['n']} 条）===")
    print(f"违规 {stats['violations']}（{stats['violation_rate']:.1%}），JSON 有效率 {stats['json_valid_rate']:.1%}")
    for src, info in stats["by_source"].items():
        print(f"  {src:16s} n={info['n']:4d} 违规率 {info['violation_rate']}")
    print(f"输出 -> {out_jsonl}")
    print(f"统计 -> {stats_path}")


if __name__ == "__main__":
    main()
