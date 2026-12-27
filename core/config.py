# -*- coding: utf-8 -*-
"""运行时配置：从环境变量或 .env 读取，避免把密钥写进代码。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    llm_backend: str = os.getenv("LLM_BACKEND", "local")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    local_llm_model: str = os.getenv("LOCAL_LLM_MODEL", "qwen3.5:4b")
    cloud_base_url: str = os.getenv("CLOUD_BASE_URL", "")
    cloud_api_key: str = os.getenv("CLOUD_API_KEY", "")
    cloud_llm_model: str = os.getenv("CLOUD_LLM_MODEL", "")
    embed_model: str = os.getenv("EMBED_MODEL", "bge-m3")
    recall_k: int = int(os.getenv("RETRIEVE_RECALL_K", "20"))
    top_k: int = int(os.getenv("RETRIEVE_TOP_K", "5"))
    dense_threshold: float = float(os.getenv("DENSE_SCORE_THRESHOLD", "0.55"))
    index_dir: Path = ROOT / "data" / "index"


settings = Settings()
