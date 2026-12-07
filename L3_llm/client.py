"""L3 层 LLM 客户端：多 provider 的 OpenAI 兼容接口。

支持 deepseek / mimo 两套配置，通过 --provider 或环境变量 L3_PROVIDER 选择。
凭据只从 L3_llm/.env 或环境变量读取，不入库。
注意：deepseek-flash 是推理模型，max_tokens 低于 1200 时思考内容会挤占输出，
导致 JSON 被截断。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / "L3_llm" / ".env"

# provider -> (key 环境变量, base_url 环境变量, base_url 默认值, model 环境变量, model 默认值)
PROVIDERS = {
    "deepseek": (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "https://api.deepseek.com",
        "DEEPSEEK_MODEL",
        "deepseek-flash",
    ),
    "mimo": (
        "MIMO_API_KEY",
        "MIMO_BASE_URL",
        "https://api.xiaomimimo.com/v1",
        "MIMO_MODEL",
        "mimo-v2.6-flash",
    ),
    "qwen": (
        "QWEN_API_KEY",
        "QWEN_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "QWEN_MODEL",
        "qwen-plus",
    ),
}


def load_env() -> None:
    """读取 L3_llm/.env，不覆盖已存在的环境变量。"""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def config(provider: str | None = None) -> dict:
    """读取指定 provider 的配置，默认取 L3_PROVIDER 或 deepseek。"""
    load_env()
    provider = (provider or os.environ.get("L3_PROVIDER") or "deepseek").strip().lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"未知 provider: {provider}（可选: {', '.join(PROVIDERS)}）")
    key_env, base_env, base_default, model_env, model_default = PROVIDERS[provider]
    key = os.environ.get(key_env, "")
    if not key:
        raise RuntimeError(f"未配置 {key_env}（写入 L3_llm/.env 或设置环境变量）")
    return {
        "provider": provider,
        "key": key,
        "base_url": os.environ.get(base_env, base_default).rstrip("/"),
        "model": os.environ.get(model_env, model_default),
    }


def chat(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 1200,
    json_mode: bool = True,
    timeout: int = 90,
    provider: str | None = None,
) -> str:
    cfg = config(provider)
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if cfg["provider"] == "qwen":
        payload["enable_thinking"] = False  # 关闭思考模式，直接输出 JSON

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{cfg['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            # 部分 provider 不支持 response_format / enable_thinking，逐项降级后重试
            if resp.status_code in (400, 422):
                if "response_format" in payload:
                    payload.pop("response_format")
                    continue
                if "enable_thinking" in payload:
                    payload.pop("enable_thinking")
                    continue
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as exc:  # 网络抖动或限流时退避重试
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{cfg['provider']} 调用失败: {last_error}")


def parse_json(text: str) -> dict:
    """容错解析：去围栏、取首尾大括号。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"响应中未找到 JSON: {text[:200]}")
    return json.loads(text[start : end + 1], strict=False)


def chat_json(messages: list[dict], **kwargs) -> dict:
    return parse_json(chat(messages, **kwargs))
