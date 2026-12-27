# -*- coding: utf-8 -*-
"""提示词模板（版本化，用于 A/B/C 对照实验）。

P1 基础版    —— 实验 B：给上下文但不约束引用与拒答
P2 约束版    —— 实验 C：强制编号引用、禁止外部知识、缺失即拒答
P3 结构化版  —— 模块二/三：强制 JSON 字段输出
"""
from __future__ import annotations

REFUSAL_TEXT = "资料不足，无法回答"

P1_BASIC = """你是一名医学科研助手。请参考下面的资料回答问题。

{context}

问题：{question}
"""

P2_CONSTRAINED = """你是一名严谨的医学科研文献助手，服务于肝肿瘤精准手术导航方向的研究者。

【回答规则】
1. 只能依据【资料】中的内容作答，禁止使用资料以外的知识，禁止推测。
2. 每一句结论后必须标注来源编号，格式为 [1]、[2]；多个来源写作 [1][3]。
3. 如果【资料】中没有足够信息回答问题，必须只回复：{refusal}
4. 如果资料只覆盖问题的一部分，先回答有依据的部分，再明确说明哪一部分资料不足。
5. 不要罗列无关文献，不要编造文献标题、作者、数据集名称或数值。
6. 回答控制在 300 字以内，使用中文，术语保留英文缩写。
7. 若问题中出现形如 2412.20418 的文献编号，请以标注该编号的资料为准；不要因为资料正文未出现该编号而判定资料不足。

【资料】
{context}

【问题】
{question}
"""

P3_STRUCTURED = """你是一名严谨的医学科研文献信息抽取助手。

请从【资料】中抽取指定字段，仅输出一个 JSON 对象，不要输出解释文字。
字段缺失时填写 null，禁止编造。

【严格约束】
1. reported_results 中的每个数值必须逐字出现在【资料】里；资料没有给出具体数值时，该字段填空数组 []。
2. datasets 只填资料中明确出现的公开数据集名称（如 LiTS、TCGA-LIHC、3DIRCADb），不要填作者单位或医院名称。
3. metrics 只填资料中明确出现的评价指标名称。
4. advantages / limitations 必须能在【资料】中找到对应表述，不要根据常识补充。
5. evidence_pages 填整数页码数组，页码必须来自【资料】中的“第 X 页”。

JSON 结构：
{{
  "research_problem": "该文献要解决的问题",
  "method": "核心方法或网络结构",
  "datasets": ["使用的数据集名称"],
  "metrics": ["评价指标"],
  "reported_results": ["带数值的结果，如 Dice=0.962"],
  "advantages": ["作者声明的优势"],
  "limitations": ["作者声明的局限或未解决问题"],
  "evidence_pages": [1, 3, 4]
}}

【资料】
{context}
"""


def format_context(chunks: list[dict], max_chars_per_chunk: int = 900) -> str:
    """把检索片段编号化，供模型引用。

    必须带上 doc_id：用户常按文献编号提问（如"2512.07574 与…有何不同"），
    早期版本只给标题与页码，导致模型找不到该编号而误判为资料不足。
    """
    blocks = []
    for i, c in enumerate(chunks, 1):
        text = c["text"][:max_chars_per_chunk]
        blocks.append(
            f"[{i}] 文献：{c['title']}（{c.get('year', 'n.d.')}）"
            f"｜文献编号：{c['doc_id']}｜位置：第 {c['page_start']} 页｜章节：{c['section']}\n{text}"
        )
    return "\n\n".join(blocks)


def build_qa_messages(question: str, chunks: list[dict], version: str = "P2", history: list[dict] | None = None) -> list[dict]:
    context = format_context(chunks)
    if version == "P1":
        system = "你是一名医学科研助手。"
        user = P1_BASIC.format(context=context, question=question)
    else:
        system = "你是严谨的医学科研文献助手，回答必须可溯源。"
        user = P2_CONSTRAINED.format(context=context, question=question, refusal=REFUSAL_TEXT)
    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(history[-4:])
    messages.append({"role": "user", "content": user})
    return messages
