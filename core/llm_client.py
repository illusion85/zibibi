# -*- coding: utf-8 -*-
"""大模型客户端：本地 Ollama 与云端 OpenAI 兼容接口共用一套调用接口。

统一返回结构：
    {"content": str, "prompt_tokens": int, "completion_tokens": int, "latency_s": float,
     "backend": str, "model": str}
"""
from __future__ import annotations

import time
from typing import Any

import requests

from core.config import settings


class LLMError(RuntimeError):
    pass


class BaseLLM:
    name = "base"

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 400,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    """本地 Ollama，通过 /api/chat 调用。"""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 600):
        self.model = model or settings.local_llm_model
        self.host = (host or settings.ollama_host).rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 400,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        t0 = time.time()
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                resp.raise_for_status()
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                time.sleep(3 * (attempt + 1))
        else:
            raise LLMError(f"Ollama 调用失败（已重试 3 次）: {last_error}") from last_error
        data = resp.json()
        return {
            "content": (data.get("message") or {}).get("content", "").strip(),
            "prompt_tokens": int(data.get("prompt_eval_count", 0)),
            "completion_tokens": int(data.get("eval_count", 0)),
            "latency_s": round(time.time() - t0, 2),
            "backend": self.name,
            "model": self.model,
        }


class OpenAICompatLLM(BaseLLM):
    """云端 OpenAI 兼容接口（DeepSeek / 通义 / GLM 等）。"""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None, timeout: int = 180):
        self.model = model or settings.cloud_llm_model
        self.base_url = (base_url or settings.cloud_base_url).rstrip("/")
        self.api_key = api_key or settings.cloud_api_key
        self.timeout = timeout
        self.name = f"cloud:{self.model}"
        if not self.api_key:
            raise LLMError("未配置 CLOUD_API_KEY，无法使用云端后端")

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.2,
        max_tokens: int = 400,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=body,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"云端调用失败: {exc}") from exc
        data = resp.json()
        usage = data.get("usage", {})
        return {
            "content": data["choices"][0]["message"]["content"].strip(),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "latency_s": round(time.time() - t0, 2),
            "backend": self.name,
            "model": self.model,
        }


def get_llm(backend: str | None = None) -> BaseLLM:
    """按配置返回客户端；backend 可显式覆盖，便于评测时切换。"""
    backend = backend or settings.llm_backend
    if backend == "local":
        return OllamaLLM()
    if backend == "cloud":
        return OpenAICompatLLM()
    raise LLMError(f"未知的 LLM_BACKEND: {backend}")
