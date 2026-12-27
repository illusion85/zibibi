# -*- coding: utf-8 -*-
"""科研智能体：计划 → 调用工具 → 观察 → 汇总。

采用"JSON 动作协议"而不是依赖模型原生 function calling，
因为本地 4B 模型的原生工具调用稳定性不足，JSON 协议可解析、可校验、可回放。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from core.jsonutil import extract_json
from core.llm_client import BaseLLM, get_llm
from tools.registry import call_tool, tool_specs

SYSTEM_PROMPT = """你是一名医学科研文献分析智能体，只能通过调用工具获取事实，禁止凭记忆回答。

【可用工具】
{tools}

【输出格式】每次只输出一个 JSON 对象，不要输出其他文字。
调用工具：
{{"thought": "为什么调用该工具", "action": "tool", "tool": "工具名", "args": {{...}}}}
结束任务：
{{"thought": "说明信息是否充分", "action": "final", "answer": "最终回答，需注明 doc_id 依据"}}

【规则】
1. 一次只调用一个工具，等待观察结果后再决定下一步。
2. 最多 {max_steps} 步，超出将被强制终止。
3. 若工具返回 found=false 或空结果，不要编造内容，应换一个工具或如实说明。
4. 最终回答必须基于观察结果，包含文献 doc_id 或页码。
5. 一旦观察结果已足以回答问题，下一步必须输出 final，不要继续调用工具收集信息。"""

SUMMARY_PROMPT = """你是医学科研文献分析助手。下面是任务与已获得的工具观察结果。

【任务】{task}

【观察结果】
{observations}

请据此写出最终回答，要求：
1. 只依据上面的观察结果，不得引入外部知识；
2. 对每一篇涉及的文献标注 doc_id；
3. 明确说明哪些结果因数据集或指标不同而不可直接比较；
4. 不超过 400 字。"""


@dataclass
class AgentStep:
    step: int
    thought: str
    tool: str
    args: dict
    ok: bool
    elapsed_s: float
    observation: str


@dataclass
class AgentResult:
    task: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    stop_reason: str = ""
    total_latency_s: float = 0.0
    llm_calls: int = 0

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "total_latency_s": round(self.total_latency_s, 2),
            "llm_calls": self.llm_calls,
            "steps": [
                {
                    "step": s.step,
                    "thought": s.thought,
                    "tool": s.tool,
                    "args": s.args,
                    "ok": s.ok,
                    "elapsed_s": s.elapsed_s,
                    "observation": s.observation[:600],
                }
                for s in self.steps
            ],
        }


class ResearchAgent:
    def __init__(self, llm: BaseLLM | None = None, max_steps: int = 8):
        self.llm = llm or get_llm()
        self.max_steps = max_steps

    def run(self, task: str, max_tokens: int = 400) -> AgentResult:
        t0 = time.time()
        system = SYSTEM_PROMPT.format(
            tools=json.dumps(tool_specs(), ensure_ascii=False, indent=2),
            max_steps=self.max_steps,
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"【任务】{task}"},
        ]
        steps: list[AgentStep] = []
        observations: list[str] = []
        llm_calls = 0
        stop_reason = "max_steps"
        seen_calls: set[str] = set()

        for i in range(1, self.max_steps + 1):
            if i >= 3:
                messages.append(
                    {"role": "user", "content": "若观察结果已足够回答问题，请立即输出 final；不要重复调用相同工具。"}
                )
            if i == self.max_steps:
                messages.append(
                    {"role": "user", "content": "这是最后一步，禁止再调用工具，必须输出 action=final 与 answer。"}
                )
            out = self.llm.chat(messages, temperature=0.1, max_tokens=max_tokens, json_mode=True)
            llm_calls += 1
            action = extract_json(out["content"])
            if action is None:
                messages.append({"role": "assistant", "content": out["content"][:300]})
                messages.append(
                    {"role": "user", "content": "上一条输出不是合法 JSON。请只输出一个 JSON 对象。"}
                )
                continue

            if action.get("action") == "final":
                stop_reason = "final"
                return AgentResult(
                    task=task,
                    answer=str(action.get("answer", "")).strip(),
                    steps=steps,
                    stop_reason=stop_reason,
                    total_latency_s=time.time() - t0,
                    llm_calls=llm_calls,
                )

            tool_name = action.get("tool", "")
            args = action.get("args", {}) or {}
            call_key = f"{tool_name}:{json.dumps(args, ensure_ascii=False, sort_keys=True)}"
            if call_key in seen_calls:
                stop_reason = "duplicate_call"
                break
            seen_calls.add(call_key)
            result = call_tool(tool_name, args)
            obs = json.dumps(result.get("result", result.get("error")), ensure_ascii=False)[:1500]
            steps.append(
                AgentStep(
                    step=i,
                    thought=str(action.get("thought", ""))[:200],
                    tool=tool_name,
                    args=args,
                    ok=bool(result["ok"]),
                    elapsed_s=result["elapsed_s"],
                    observation=obs,
                )
            )
            observations.append(f"第 {i} 步 {tool_name} 返回：{obs}")
            messages.append({"role": "assistant", "content": out["content"][:300]})
            messages.append({"role": "user", "content": f"【观察】{obs}"})

        answer = self._force_summary(task, observations, max_tokens)
        llm_calls += 1
        return AgentResult(
            task=task,
            answer=answer,
            steps=steps,
            stop_reason=stop_reason,
            total_latency_s=time.time() - t0,
            llm_calls=llm_calls,
        )

    def _force_summary(self, task: str, observations: list[str], max_tokens: int) -> str:
        if not observations:
            return "未能获得有效工具结果，无法形成回答。"
        out = self.llm.chat(
            [
                {"role": "system", "content": "你是严谨的科研分析助手，只依据给定观察结果作答。"},
                {
                    "role": "user",
                    "content": SUMMARY_PROMPT.format(task=task, observations="\n".join(observations)[:6000]),
                },
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return out["content"]
