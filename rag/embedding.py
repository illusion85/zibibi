# -*- coding: utf-8 -*-
"""Ollama 向量化客户端。"""
from __future__ import annotations

import os
import time

import numpy as np
import requests

DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")


class OllamaEmbedder:
    def __init__(self, model: str = DEFAULT_EMBED_MODEL, host: str = DEFAULT_HOST, timeout: int = 300):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def embed(self, texts: list[str], batch_size: int = 16, max_retries: int = 3) -> np.ndarray:
        """批量向量化，返回 L2 归一化后的矩阵。"""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_error: Exception | None = None
            for attempt in range(max_retries):
                try:
                    resp = requests.post(
                        f"{self.host}/api/embed",
                        json={"model": self.model, "input": batch},
                        timeout=self.timeout,
                    )
                    resp.raise_for_status()
                    vectors.extend(resp.json()["embeddings"])
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    time.sleep(2 * (attempt + 1))
            else:
                raise RuntimeError(f"向量化失败（batch {start}）: {last_error}")
        arr = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
