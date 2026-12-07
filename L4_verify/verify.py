"""L4 事实验证：规则校验 + NLI 一致性筛查，把不可核验的结论挡在报告之外。

输入：L3 的预测 jsonl（需含 text / is_risk / risk_type / law_refs / valid_law_refs
      / evidence / evidence_hit / retrieved / gold_label / gold_type）。
输出：逐条验证结果 jsonl + 汇总报告 json。

四层校验（引用/类型只警告，证据硬拦截）：
  1. 引用校验：law_refs 是否落在检索到的原文里，不通过记 warning
  2. 类型-引用一致性：引用条号是否属于该风险类型的 law_refs，不通过记 warning
  3. 证据校验：evidence 必须是条款原文的连续子串，不通过则剔除
  4. NLI 校验（可选）：
     - legal：条款-法条二分类（在 nli_pairs 数据上微调），支持概率低于阈值则拦截
     - generic：通用 StructBERT NLI，矛盾概率占优则拦截

用法：
  python L4_verify/verify.py --input L3_llm/outputs/l3_pred_deepseek_td_clean_type_driven.jsonl --tag deepseek_td_clean_rules --nli-mode none
  python L4_verify/verify.py --input ... --nli-mode generic
  python L4_verify/verify.py --input ... --no-nli
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "L3_llm"))

from l3_pipeline import _article_nums, load_type_laws  # noqa: E402

TAXONOMY = ROOT / "chinese_dataset_setup" / "config" / "taxonomy.yaml"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MAX_LEN = 512


def load_type_names() -> dict[str, dict]:
    tax = yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))
    return {
        rt["id"]: {"name": rt["name"], "level": rt["level"], "category": cat["name"]}
        for cat in tax["categories"]
        for rt in cat["risk_types"]
    }


class NLIChecker:
    """中文 NLI 三分类（StructBERT）。

    权重键带 `encoder.` 前缀且 config 缺 model_type，这里手动映射到 BertForSequenceClassification。
    标签顺序实测为 [contradiction, entailment, neutral]，启动时用常识对自检。
    """

    LABELS = ("contradiction", "entailment", "neutral")

    def __init__(self, device: str = "cuda") -> None:
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

        candidates = [p.parent for p in MODEL_DIR.rglob("config.json") if "legal_nli" not in p.parts]
        if not candidates:
            raise FileNotFoundError(f"未找到通用 NLI 权重: {MODEL_DIR}")
        path = candidates[0]
        self.torch = torch
        self.device = device
        cfg = BertConfig.from_json_file(str(path / "config.json"))
        cfg.num_labels = 3
        cfg.id2label = {i: n for i, n in enumerate(self.LABELS)}
        cfg.label2id = {n: i for i, n in enumerate(self.LABELS)}
        self.model = BertForSequenceClassification(cfg)
        state = torch.load(str(path / "pytorch_model.bin"), map_location="cpu", weights_only=False)
        mapped = {}
        for k, v in state.items():
            if k.startswith("encoder."):
                mapped["bert." + k[len("encoder."):]] = v
            elif k.startswith("classifier."):
                mapped[k] = v
        self.model.load_state_dict(mapped, strict=False)
        self.model.to(device).eval()
        self.tok = BertTokenizer.from_pretrained(str(path))
        self._sanity_check()

    def _sanity_check(self) -> None:
        """用常识对确认标签顺序，防止把整列概率读反。"""
        p = "一个男人正在弹吉他。"
        ent = self._probs(p, "一个男人正在演奏乐器。")
        con = self._probs(p, "一个女人正在做饭。")
        if ent.argmax() != 1 or con.argmax() == 1:
            raise RuntimeError(f"NLI 标签顺序与预期不符: {ent} / {con}")

    def _probs(self, premise: str, hypothesis: str):
        import numpy as np

        inputs = self.tok(premise, hypothesis, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0]
        return np.asarray(logits.softmax(-1).cpu(), dtype="float32")

    def score(self, premise: str, hypothesis: str) -> dict:
        probs = self._probs(premise, hypothesis)
        return {name: float(probs[i]) for i, name in enumerate(self.LABELS)}


class LegalNLIChecker:
    """法律 NLI 二分类：输入（条款, 法条），输出该法条可作为违法依据的概率。

    权重由 L4_verify/train_nli.py 在 nli_pairs 数据上微调得到。
    """

    def __init__(self, weights_dir: str | Path, device: str = "cuda") -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(weights_dir)
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"未找到法律 NLI 权重: {path}，先运行 L4_verify/train_nli.py")
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(device).eval()

    def support_prob(self, clause: str, law_text: str) -> float:
        inputs = self.tok(clause, law_text, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        # 训练时 PairDataset 只喂 input_ids / attention_mask，推理必须保持一致，
        # 否则 token_type_ids 会引入训练时没见过的 segment embedding，分数被压低。
        inputs.pop("token_type_ids", None)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0]
        return float(self.torch.softmax(logits.float(), -1)[1].cpu())


def cited_law_texts(row: dict) -> list[str]:
    """把 law_refs 映射到 retrieved 中的法条原文，供条款-法条二分类使用。"""
    retrieved = [item.get("text", "") for item in (row.get("retrieved") or [])]
    out: list[str] = []
    for ref in row.get("law_refs") or []:
        nums = _article_nums(ref)
        for text in retrieved:
            if text and nums & _article_nums(text):
                if text not in out:
                    out.append(text)
                break
    return out


def rule_check(row: dict, type_laws: dict[str, list[str]] | None = None) -> dict:
    refs = [r for r in row.get("law_refs") or []]
    valid = [r for r in row.get("valid_law_refs") or []]
    cite_ok = bool(refs) and len(valid) == len(refs)
    evidence_ok = bool(row.get("evidence_hit"))
    type_ok = (row.get("risk_type") == "NONE") or bool(row.get("risk_type"))

    # 引用是否属于该风险类型对应的法定依据
    type_refs_ok = True
    if type_laws and refs:
        allowed = set()
        for line in type_laws.get(row.get("risk_type", ""), []):
            allowed |= _article_nums(line)
        type_refs_ok = bool(allowed) and all(_article_nums(r) & allowed for r in refs)

    return {"cite_ok": cite_ok, "evidence_ok": evidence_ok, "type_ok": type_ok, "type_refs_ok": type_refs_ok}


def refs_of(row: dict) -> list[str]:
    return [str(r).strip() for r in (row.get("law_refs") or []) if str(r).strip()]


def build_hypothesis(row: dict, types: dict[str, dict]) -> str:
    info = types.get(row.get("risk_type", ""), {})
    name = info.get("name") or row.get("risk_type", "")
    return f"该劳动合同条款存在「{name}」的违法风险。"


def build_premise(row: dict) -> str:
    laws = "；".join(item["text"] for item in (row.get("retrieved") or [])[:2])
    return f"{row['text']}\n相关法条：{laws}" if laws else row["text"]


def verify_row(
    row: dict,
    checker,
    types: dict,
    threshold: float,
    type_laws: dict | None = None,
    mode: str = "generic",
) -> dict:
    rules = rule_check(row, type_laws)
    out = {**row, **rules, "nli": None, "l4_pass": True, "l4_reason": "", "l4_warnings": ""}

    if int(row.get("is_risk", 0)) != 1:
        return out

    reasons: list[str] = []
    warnings: list[str] = []
    # 引用与类型不一致只记为警告：这两层在 125 条上拦截过金标风险，降级后保留可审计性
    if not refs_of(row):
        warnings.append("缺少引用")
    elif not rules["cite_ok"]:
        warnings.append("引用不在检索范围")
    if refs_of(row) and not rules["type_refs_ok"]:
        warnings.append("引用与风险类型不符")
    if not rules["evidence_ok"]:
        reasons.append("证据非原文子串")

    if checker is not None and not reasons:
        if mode == "legal":
            laws = cited_law_texts(row)
            if laws:
                probs = [checker.support_prob(row["text"], text) for text in laws]
                best = max(probs)
                out["nli"] = {
                    "support": round(best, 4),
                    "pairs": len(laws),
                    "per_law": [round(p, 4) for p in probs],
                }
                # 所有被引法条里只要有一条能支撑违法认定就放行
                if best < threshold:
                    reasons.append(f"法律NLI不支持({best:.2f})")
        else:
            scores = checker.score(build_premise(row), build_hypothesis(row, types))
            out["nli"] = {k: round(v, 4) for k, v in scores.items()}
            # 只在模型明确判为矛盾且矛盾概率占优时拦截，避免误伤召回
            if scores["contradiction"] >= threshold and scores["contradiction"] > scores["entailment"]:
                reasons.append(f"NLI 判为矛盾({scores['contradiction']:.2f})")

    out["l4_pass"] = not reasons
    out["l4_reason"] = "；".join(reasons)
    out["l4_warnings"] = "；".join(warnings)
    return out


def metrics(rows: list[dict], pred_key: str) -> dict:
    tp = sum(1 for r in rows if r[pred_key] == 1 and r["gold_label"] == 1)
    fp = sum(1 for r in rows if r[pred_key] == 1 and r["gold_label"] == 0)
    fn = sum(1 for r in rows if r[pred_key] == 0 and r["gold_label"] == 1)
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {"precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--nli-mode", choices=["legal", "generic", "none"], default="legal",
                        help="legal=条款-法条二分类；generic=通用 StructBERT；none=只跑规则")
    parser.add_argument("--nli-weights", default=str(MODEL_DIR / "legal_nli_aug"),
                        help="legal 模式权重目录（默认是纳入合成条款后重训的版本）")
    parser.add_argument("--threshold", type=float, default=None,
                        help="拦截阈值；legal 默认 0.1（支持概率下限，dev 端到端选点），generic 默认 0.6（矛盾概率上限）")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-nli", action="store_true", help="等价于 --nli-mode none")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    src = Path(args.input)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    types = load_type_names()
    mode = "none" if args.no_nli else args.nli_mode
    threshold = args.threshold if args.threshold is not None else (0.1 if mode == "legal" else 0.6)
    if mode == "legal":
        checker = LegalNLIChecker(args.nli_weights, args.device)
    elif mode == "generic":
        checker = NLIChecker(args.device)
    else:
        checker = None
    type_laws = load_type_laws()

    verified = [verify_row(r, checker, types, threshold, type_laws, mode) for r in rows]
    for r in verified:
        r["l4_is_risk"] = int(r["is_risk"]) if r["l4_pass"] else 0

    risk_rows = [r for r in verified if int(r["is_risk"]) == 1]
    blocked = [r for r in risk_rows if not r["l4_pass"]]
    kept = [r for r in risk_rows if r["l4_pass"]]
    blocked_correct = sum(1 for r in blocked if r["gold_label"] == 1)
    blocked_wrong = sum(1 for r in blocked if r["gold_label"] == 0)

    report = {
        "input": str(src),
        "rows": len(verified),
        "threshold": threshold,
        "nli": checker is not None,
        "nli_mode": mode,
        "nli_weights": args.nli_weights if mode == "legal" else "",
        "risk_pred": len(risk_rows),
        "blocked": len(blocked),
        "blocked_rate": round(len(blocked) / len(risk_rows), 4) if risk_rows else 0.0,
        "blocked_gold_risk": blocked_correct,
        "blocked_gold_normal": blocked_wrong,
        "kept_with_valid_citation": sum(1 for r in kept if r["cite_ok"]),
        "warned": sum(1 for r in risk_rows if r.get("l4_warnings")),
        "kept_with_warnings": sum(1 for r in kept if r.get("l4_warnings")),
        "l3_metrics": metrics(verified, "is_risk"),
        "l4_metrics": metrics(verified, "l4_is_risk"),
        "warnings": {k: sum(1 for r in risk_rows if k in r.get("l4_warnings", "")) for k in ("缺少引用", "引用不在", "类型不符")},
        "reasons": {k: sum(1 for r in blocked if k in r["l4_reason"]) for k in ("证据", "NLI")},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or src.stem
    out_jsonl = OUT_DIR / f"l4_verified_{tag}.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in verified) + "\n", encoding="utf-8")
    (OUT_DIR / f"l4_report_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== L4 验证（{report['rows']} 条，threshold={threshold}，NLI={mode}）===")
    print(f"风险预测 {report['risk_pred']}，拦截 {report['blocked']}（{report['blocked_rate']:.1%}）")
    print(f"  拦截中金标确实为风险 {blocked_correct} 条，金标正常 {blocked_wrong} 条")
    print(f"  警告 {report['warned']} 条（不拦截）{report['warnings']}")
    print(f"  L3  P {report['l3_metrics']['precision']} R {report['l3_metrics']['recall']} F1 {report['l3_metrics']['f1']}")
    print(f"  L4  P {report['l4_metrics']['precision']} R {report['l4_metrics']['recall']} F1 {report['l4_metrics']['f1']}")
    print(f"  拦截原因 {report['reasons']}")
    print(f"报告 -> {OUT_DIR / f'l4_report_{tag}.json'}")


if __name__ == "__main__":
    main()
