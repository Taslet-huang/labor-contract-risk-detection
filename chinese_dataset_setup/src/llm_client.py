"""统一的 OpenAI 兼容客户端，支持 doubao / deepseek / qwen / kimi。

所有厂商均通过 base_url + model + api_key 调用，密钥只从环境变量读取。
"""

from __future__ import annotations

import json
import os
import re
import time

from openai import OpenAI

from common import load_config

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def resolve_provider(name: str) -> tuple[dict, dict]:
    cfg = load_config()
    providers = cfg["providers"]
    roles = cfg.get("roles", {})
    provider_name = roles.get(name, name)
    if provider_name not in providers:
        raise KeyError(f"未配置的 provider: {provider_name}，可选: {list(providers)}")
    provider = dict(providers[provider_name])
    provider["name"] = provider_name
    api_key = os.environ.get(provider["api_key_env"], "").strip()
    if not api_key:
        raise RuntimeError(
            f"环境变量 {provider['api_key_env']} 未设置，请先配置 {provider_name} 的 API Key"
        )
    provider["api_key"] = api_key
    return provider, cfg


def make_client(provider: dict, cfg: dict) -> OpenAI:
    return OpenAI(
        api_key=provider["api_key"],
        base_url=provider["base_url"],
        timeout=cfg.get("pipeline", {}).get("request_timeout", 120),
    )


def chat(
    client: OpenAI,
    provider: dict,
    messages: list[dict],
    json_mode: bool = True,
    temperature: float | None = None,
    max_tokens: int = 2000,
) -> str:
    """带重试的对话调用；模型不支持 response_format 时自动降级。"""
    retries = 3
    last_err: Exception | None = None
    for attempt in range(retries):
        kwargs = {
            "model": provider["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": provider.get("temperature", 0.1) if temperature is None else temperature,
        }
        if json_mode and provider.get("json_mode", True):
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if "response_format" in str(exc) and "response_format" in kwargs:
                # 部分模型不支持该参数，去掉后重试一次
                kwargs.pop("response_format", None)
                try:
                    resp = client.chat.completions.create(**kwargs)
                    return resp.choices[0].message.content or ""
                except Exception as inner:  # noqa: BLE001
                    last_err = inner
            time.sleep(2**attempt)
    raise RuntimeError(f"调用 {provider['name']} 失败: {last_err}") from last_err


def parse_json(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("模型返回空响应")
    match = _FENCE.search(text)
    body = match.group(1) if match else text
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"响应中未找到 JSON 对象: {text[:200]}")
    # strict=False 容忍字符串内的裸换行，降低生成式任务的结构化失败率
    return json.loads(body[start : end + 1], strict=False)
