"""NFEC 银标补标：用 LLM 判定风险合同中未标注条款（label=-1）是否有风险。

背景：`data/nfec/clauses_train.jsonl` 里 label=-1 的条款是"风险合同中未被标注的条款"，
现在既不参与训练也不参与评测，导致条款级指标只能报严格口径（F1 0.97），放宽口径会掉到
0.45。本脚本把这批条款交给 LLM 做二分类 + 8 类要素标注，产出
`data/nfec/silver_train.jsonl`，供 `L1_zh/train_nfec.py --include-silver` 使用。

约束：
  - 只允许对 train 补标；dev/test 禁止，否则等于把测试集喂进训练；
  - 相同条款文本只调用一次（模板条款大量重复），结果再按 clause_id 展开；
  - 断点续跑：输出文件里已存在的 clause_id 自动跳过；
  - 凭据只从 L3_llm/.env 或环境变量读取（见 L3_llm/client.py）。

用法：
  python chinese_dataset_setup/src/s8_label_silver.py --dry-run                 # 只打印 prompt
  python chinese_dataset_setup/src/s8_label_silver.py --provider deepseek --workers 8
  python chinese_dataset_setup/src/s8_label_silver.py --limit 40 --workers 2    # 冒烟
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "L3_llm"))

from client import chat_json, config  # noqa: E402

DATA_DIR = ROOT / "data" / "nfec"
TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "nfec_taxonomy.yaml"
LOCK = threading.Lock()

SYSTEM_PROMPT = """你是中国新业态用工合同的风险审查专家。给定若干合同条款，逐条判断该条款是否使劳动者处于不利地位、构成用工风险，并从给定的 8 类风险要素中选出对应类别。

判定规则：
1. 只看该条款文本本身，不要根据合同其他条款或整体印象推断。
2. 条款限制劳动者权利、加重劳动者义务、转嫁用人单位责任、规避劳动关系或法定责任、单方赋予平台/甲方决定性权力 → 输出 1。
   特别注意：只要条款赋予甲方单方调整报酬、计价规则、抽成、结算周期或考核结果的权力，
   即使附加了"提前通知""双方协商"或"保障已结算权益"等限制，也属于报酬单方控制 → 输出 1。
3. 中性的服务描述、纯业务流程说明、仅授予劳动者权利、常规且对等的程序性约定 → 输出 0。不要因为合同整体有风险就把普通条款标成 1。
4. label=1 时 risk_types 从给定类别中选 1~2 个（用类别名称，不要用编号）；label=0 时必须为空数组。
5. reason 用不超过 40 字说明判断要点。
6. 必须覆盖输入的每一条 id，不得遗漏、不得新增。
7. 以下情形不单独构成风险，输出 0：不可抗力导致的免责、顺延或费用调整（《民法典》第590条允许）；
   对等的违约责任与损失赔偿分配；针对违法、洗钱、逃税等行为的合理追偿；平台选择合作供应商、
   承运商或调整业务方案（不涉及解除与劳动者的合作）；仅规定通知义务或结算保障、
   但未赋予甲方单方调价权的程序性约定。
只输出 JSON，不要输出其他内容。"""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_types() -> list[dict]:
    cfg = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    types = cfg["categories"][0]["risk_types"]
    return [{"id": t["id"], "name": t["name"], "criteria": t["criteria"]} for t in types]


def taxonomy_block(types: list[dict]) -> str:
    lines = []
    for t in types:
        criteria = t["criteria"].strip().replace("\n", " ")
        if len(criteria) > 110:
            criteria = criteria[:110] + "…"
        lines.append(f"- {t['name']}：{criteria}")
    return "\n".join(lines)


def build_messages(batch: list[dict], types: list[dict]) -> list[dict]:
    items = [{"id": i, "clause": row["text"].strip()} for i, row in enumerate(batch, 1)]
    user = (
        f"8 类风险要素：\n{taxonomy_block(types)}\n\n"
        f"待判条款（共 {len(items)} 条）：\n"
        f"{json.dumps(items, ensure_ascii=False)}\n\n"
        '输出格式：{"items":[{"id":1,"label":1,"risk_types":["从属性控制"],"reason":"…"}]}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def label_batch(batch: list[dict], types: list[dict], provider: str) -> dict[int, dict] | None:
    """返回 {batch 内序号: {label, risk_types, reason}}；两次尝试仍不完整则返回 None。"""
    name_of = {t["name"]: t["name"] for t in types}
    for _ in range(2):
        try:
            obj = chat_json(build_messages(batch, types), max_tokens=3000, provider=provider)
            got: dict[int, dict] = {}
            for item in obj.get("items", []):
                idx = int(item.get("id", 0))
                if not 1 <= idx <= len(batch) or idx in got:
                    continue
                label = int(item.get("label", -1))
                if label not in (0, 1):
                    continue
                names = []
                for raw in item.get("risk_types") or []:
                    name = name_of.get(str(raw).strip())
                    if name and name not in names:
                        names.append(name)
                got[idx] = {"label": label, "risk_types": names if label == 1 else [],
                            "reason": str(item.get("reason", ""))[:120]}
            if len(got) == len(batch):
                return got
        except Exception as exc:  # JSON 截断、限流、网络错误都在这里重试
            print(f"  [warn] 批次失败: {exc}", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train"])
    parser.add_argument("--provider", default=None, help="deepseek / mimo / qwen，默认读 L3_PROVIDER")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8, help="每次调用的条款数")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条（冒烟用）")
    parser.add_argument("--sample", type=int, default=0, help="跨合同随机抽 N 条（冒烟用）")
    parser.add_argument("--out", default=None, help="输出文件，默认 data/nfec/silver_{split}.jsonl")
    parser.add_argument("--max-per-contract", type=int, default=0,
                        help="每份合同最多抽多少条，0 表示全部")
    parser.add_argument("--dry-run", action="store_true", help="只打印第一批 prompt，不调用 API")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    types = load_types()
    out_path = Path(args.out) if args.out else DATA_DIR / f"silver_{args.split}.jsonl"
    done_ids = {r["clause_id"] for r in read_jsonl(out_path)}

    rows = [r for r in read_jsonl(DATA_DIR / f"clauses_{args.split}.jsonl")
            if r["label"] == -1 and r["clause_id"] not in done_ids]
    rng = random.Random(args.seed)
    if args.max_per_contract > 0:
        by_doc: dict[str, list[dict]] = {}
        for r in rows:
            by_doc.setdefault(r["doc_id"], []).append(r)
        rows = [r for doc in by_doc.values()
                for r in rng.sample(doc, min(len(doc), args.max_per_contract))]
    if args.sample > 0:
        rows = rng.sample(rows, min(len(rows), args.sample))
    if args.limit > 0:
        rows = rows[: args.limit]

    # 相同文本只打一次标，结果按 clause_id 展开
    by_text: dict[str, list[dict]] = {}
    for r in rows:
        by_text.setdefault(r["text"].strip(), []).append(r)
    texts = list(by_text)
    batches = [texts[i:i + args.batch_size] for i in range(0, len(texts), args.batch_size)]

    print(f"split={args.split} 待补标条款 {len(rows)} 条（去重后 {len(texts)} 条），"
          f"批次数 {len(batches)}，已完成 {len(done_ids)} 条", flush=True)

    if args.dry_run:
        first = [{"text": t} for t in texts[: args.batch_size]]
        for msg in build_messages(first, types):
            print(f"\n[{msg['role']}]\n{msg['content']}")
        return

    provider = config(args.provider)["provider"]  # 缺 key 时在这里报错退出

    def work(batch: list[str]) -> tuple[list[str], dict[int, dict] | None]:
        return batch, label_batch([{"text": t} for t in batch], types, provider)

    stats = {"texts": 0, "risk_texts": 0, "clauses": 0, "risk_clauses": 0, "errors": 0}
    type_counter: dict[str, int] = {t["name"]: 0 for t in types}

    with out_path.open("a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, b) for b in batches]
        for i, fut in enumerate(as_completed(futures), 1):
            batch, result = fut.result()
            if result is None:
                stats["errors"] += len(batch)
                continue
            with LOCK:
                for idx, text in enumerate(batch, 1):
                    item = result[idx]
                    stats["texts"] += 1
                    stats["risk_texts"] += item["label"]
                    for name in item["risk_types"]:
                        type_counter[name] += 1
                    for r in by_text[text]:
                        fout.write(json.dumps({
                            "clause_id": r["clause_id"], "doc_id": r["doc_id"],
                            "clause_no": r["clause_no"], "text": text,
                            "label": item["label"], "risk_types": item["risk_types"],
                            "reason": item["reason"], "silver": True,
                            "provider": provider,
                        }, ensure_ascii=False) + "\n")
                        stats["clauses"] += 1
                        stats["risk_clauses"] += item["label"]
                fout.flush()
            if i % 20 == 0:
                print(f"  批次 {i}/{len(batches)}：条款 {stats['clauses']} 条，"
                      f"风险 {stats['risk_clauses']} 条", flush=True)

    print(f"\n完成：新增 {stats['clauses']} 条银标（风险 {stats['risk_clauses']}，"
          f"占比 {stats['risk_clauses'] / max(1, stats['clauses']):.3f}），"
          f"失败批次条款 {stats['errors']} 条 -> {out_path}")
    print("要素分布：" + "，".join(f"{k} {v}" for k, v in type_counter.items()))


if __name__ == "__main__":
    main()
