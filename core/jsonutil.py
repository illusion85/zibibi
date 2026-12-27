# -*- coding: utf-8 -*-
"""JSON 解析工具：本地小模型输出常带说明文字或 ```json 包裹，需要稳健抽取。"""
from __future__ import annotations

import json
import re

FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """从模型输出中抽取第一个 JSON 对象，失败返回 None。"""
    if not text:
        return None
    fenced = FENCE_RE.search(text)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for raw in candidates:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return None
