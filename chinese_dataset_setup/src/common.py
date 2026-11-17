"""公共工具：路径、数据读写、条款切分、标签体系加载。"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
PROMPT_DIR = ROOT / "prompts"
DATA_DIR = ROOT / "data"
ENV_FILE = ROOT / ".env"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLED_DIR = DATA_DIR / "sampled"
ANNOTATED_DIR = DATA_DIR / "annotated"
AUGMENTED_DIR = DATA_DIR / "augmented"
FINAL_DIR = DATA_DIR / "final"
ALT_TEST_DIR = DATA_DIR / "alt_test"


def _load_env_file() -> None:
    """读取同目录 .env（KEY=VALUE），不覆盖已存在的环境变量。"""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_env_file()


def ensure_dirs() -> None:
    for d in (
        PROCESSED_DIR,
        SAMPLED_DIR,
        ANNOTATED_DIR,
        AUGMENTED_DIR,
        FINAL_DIR,
        ALT_TEST_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> dict:
    return load_yaml(CONFIG_DIR / "pipeline.yaml")


def load_taxonomy() -> dict:
    return load_yaml(CONFIG_DIR / "taxonomy.yaml")


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """先写临时文件再原子替换，避免中途中断把已有结果截断。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


_NUM_PREFIX = re.compile(
    r"^\s*(?:第[一二三四五六七八九十百零\d]+条[、.．:：]?|[(（]?\d+[)）.、．]|[一二三四五六七八九十]+[、.．])\s*"
)
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\ufeff]")
_SPACE = re.compile(r"[ \t\u3000]+")


def clean_text(text: str) -> str:
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACE.sub(" ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def split_clauses(text: str, min_len: int = 8, max_len: int = 220) -> list[str]:
    """按行切分条款；过滤标题行，超长段落按句聚合到 max_len 以内。"""
    clauses: list[str] = []
    for raw_line in clean_text(text).split("\n"):
        line = _NUM_PREFIX.sub("", raw_line).strip()
        if not line:
            continue
        # 标题行：很短且无标点，作为条款没有判定意义
        if len(line) <= 12 and not re.search(r"[，。；]", line):
            continue
        if len(line) <= max_len:
            clauses.append(line)
            continue
        buf = ""
        for seg in re.split(r"(?<=[。；！？])", line):
            seg = seg.strip()
            if not seg:
                continue
            if len(buf) + len(seg) <= max_len:
                buf += seg
            else:
                if buf:
                    clauses.append(buf)
                buf = seg
        if buf:
            clauses.append(buf)
    return [c for c in clauses if len(c) >= min_len]


def load_raw_docs(raw_dir: Path = RAW_DIR) -> list[dict]:
    """支持 .json（对象数组）、.jsonl、.txt（一文件一份合同）。"""
    docs: list[dict] = []
    if not Path(raw_dir).exists():
        return docs
    for path in sorted(Path(raw_dir).iterdir()):
        if path.suffix == ".jsonl":
            docs.extend(read_jsonl(path))
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            docs.extend(obj if isinstance(obj, list) else [obj])
        elif path.suffix == ".txt":
            docs.append(
                {
                    "doc_id": path.stem,
                    "source": "local_txt",
                    "industry": "未知",
                    "contract_type": "未知",
                    "text": path.read_text(encoding="utf-8"),
                }
            )
    for i, doc in enumerate(docs):
        doc.setdefault("doc_id", f"doc_{i:04d}")
        doc.setdefault("industry", "未知")
        doc.setdefault("contract_type", "未知")
        doc.setdefault("source", "unknown")
    return docs


def risk_index(taxonomy: dict) -> dict[str, dict]:
    """risk_type id -> 风险类型信息（附带所属大类）。"""
    index: dict[str, dict] = {}
    for cat in taxonomy["categories"]:
        for rt in cat["risk_types"]:
            index[rt["id"]] = {
                **rt,
                "category": cat["id"],
                "category_name": cat["name"],
            }
    return index


def taxonomy_text(taxonomy: dict) -> str:
    """压缩成提示词可用的纯文本清单。"""
    lines: list[str] = []
    for cat in taxonomy["categories"]:
        lines.append(f"[{cat['id']}] {cat['name']} | 主要法条: {'、'.join(cat.get('law_refs', []))}")
        for rt in cat["risk_types"]:
            lines.append(
                f"  - {rt['id']} {rt['name']} | 等级:{rt['level']} | 要点:{rt['criteria']} "
                f"| 法条:{'、'.join(rt.get('law_refs', []))}"
            )
    return "\n".join(lines)


def cohen_kappa(a: list, b: list) -> float:
    if not a or len(a) != len(b):
        return 0.0
    labels = sorted(set(a) | set(b))
    idx = {lab: i for i, lab in enumerate(labels)}
    n, m = len(a), len(labels)
    mat = [[0] * m for _ in range(m)]
    for x, y in zip(a, b):
        mat[idx[x]][idx[y]] += 1
    po = sum(mat[i][i] for i in range(m)) / n
    row = [sum(mat[i]) / n for i in range(m)]
    col = [sum(mat[i][j] for i in range(m)) / n for j in range(m)]
    pe = sum(row[i] * col[i] for i in range(m))
    if pe == 1:
        # 双方都只使用同一个类别时 Kappa 无定义，按是否完全一致给出 1/0
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def value_counts(rows: list[dict], key: str) -> dict:
    return dict(Counter(str(r.get(key, "")) for r in rows).most_common())
