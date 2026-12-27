# -*- coding: utf-8 -*-
"""工具注册表：把能力暴露为可被智能体调用的函数，并记录 schema。"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]


REGISTRY: dict[str, Tool] = {}


def register(name: str, description: str, parameters: dict) -> Callable:
    def wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
        REGISTRY[name] = Tool(name=name, description=description, parameters=parameters, func=func)
        return func

    return wrapper


def tool_specs() -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "parameters": t.parameters}
        for t in REGISTRY.values()
    ]


def call_tool(name: str, args: dict) -> dict:
    """执行工具并统一返回结构，便于记录 trace 与评测。"""
    if name not in REGISTRY:
        return {"ok": False, "error": f"未知工具: {name}", "elapsed_s": 0.0}
    t0 = time.time()
    try:
        result = REGISTRY[name].func(**args)
        return {"ok": True, "result": result, "elapsed_s": round(time.time() - t0, 2)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.time() - t0, 2)}
