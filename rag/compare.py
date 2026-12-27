# -*- coding: utf-8 -*-
"""文献结构化抽取与对比（模块二）。

原则：抽取结果必须带页码证据；对比表由结构化字段确定性拼装，
大模型只负责抽取与撰写差异说明，不负责计算。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from core.jsonutil import extract_json
from core.llm_client import BaseLLM
from core.prompts import P3_STRUCTURED, format_context

SECTION_PRIORITY = {
    "abstract": 0,
    "front": 1,
    "method": 2,
    "experiment": 3,
    "results": 4,
    "introduction": 5,
    "conclusion": 6,
}

PROFILE_FIELDS = (
    "research_problem",
    "method",
    "datasets",
    "metrics",
    "reported_results",
    "advantages",
    "limitations",
    "evidence_pages",
)


@dataclass
class PaperProfile:
    doc_id: str
    title: str
    year: str
    profile: dict = field(default_factory=dict)
    raw_output: str = ""
    parse_ok: bool = False
    latency_s: float = 0.0
    verification: dict = field(default_factory=dict)

    def to_row(self) -> dict:
        row = {"doc_id": self.doc_id, "title": self.title, "year": self.year}
        for k in PROFILE_FIELDS:
            row[k] = self.profile.get(k)
        return row


def verify_profile(profile: dict, context: str) -> dict:
    """数值级归因校验：抽出的数值/术语必须能在原文中找到，否则标记为未溯源。

    这是针对实测发现的"编造 Dice=0.962"问题的直接防护。
    """
    ctx_lower = context.lower()
    report = {
        "verified_results": [],
        "unverified_results": [],
        "verified_datasets": [],
        "unverified_datasets": [],
        "verified_metrics": [],
        "unverified_metrics": [],
    }

    for item in profile.get("reported_results") or []:
        s = str(item)
        numbers = re.findall(r"\d+(?:\.\d+)?", s)
        abbrs = re.findall(r"[A-Z][A-Za-z]*\d+", s)
        ok = bool(numbers) and all(n in context for n in numbers) and all(a in context for a in abbrs)
        key = "verified_results" if ok else "unverified_results"
        report[key].append(s)

    for item in profile.get("datasets") or []:
        s = str(item)
        ok = len(s) > 2 and s.lower()[:20] in ctx_lower
        key = "verified_datasets" if ok else "unverified_datasets"
        report[key].append(s)

    for item in profile.get("metrics") or []:
        s = str(item)
        ok = len(s) > 1 and s.lower() in ctx_lower
        key = "verified_metrics" if ok else "unverified_metrics"
        report[key].append(s)

    return report


def collect_paper_context(chunks: list[dict], doc_id: str, max_chars: int = 5000) -> tuple[str, list[dict]]:
    """按章节配额挑选片段，保证摘要、方法、实验三部分都进入上下文。

    只按优先级顺序截取会导致实验段被整体排除，从而抽不到数据集与指标，
    因此改为逐章节配额选取。
    """
    own = [c for c in chunks if c["doc_id"] == doc_id]
    by_section: dict[str, list[dict]] = {}
    for c in own:
        by_section.setdefault(c["section"], []).append(c)
    for items in by_section.values():
        items.sort(key=lambda c: c["page_start"])

    quotas = {"abstract": 2, "front": 2, "method": 3, "experiment": 3, "results": 3, "conclusion": 1}
    picked: list[dict] = []
    total = 0
    for section in ("abstract", "front", "method", "experiment", "results", "conclusion"):
        for c in by_section.get(section, [])[: quotas.get(section, 0)]:
            if total + c["n_chars"] > max_chars and picked:
                break
            picked.append(c)
            total += c["n_chars"]
    if not picked:
        picked = sorted(own, key=lambda c: SECTION_PRIORITY.get(c["section"], 9))[:4]
    picked.sort(key=lambda c: (SECTION_PRIORITY.get(c["section"], 9), c["page_start"]))
    return format_context(picked), picked


def extract_profile(llm: BaseLLM, chunks: list[dict], doc_id: str, max_chars: int = 5000) -> PaperProfile:
    context, picked = collect_paper_context(chunks, doc_id, max_chars)
    if not picked:
        raise ValueError(f"知识库中不存在文献 {doc_id}")

    title = picked[0]["title"]
    year = str(picked[0].get("year", "n.d."))
    prompt = P3_STRUCTURED.format(context=context)
    out = llm.chat(
        [
            {"role": "system", "content": "你只输出 JSON，不输出任何解释或多余文字。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=900,
        json_mode=True,
    )
    profile = extract_json(out["content"])
    if profile is None:
        # 重试一次，明确要求纯 JSON
        retry = llm.chat(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象，禁止输出代码块标记、注释或解释。"},
                {"role": "user", "content": prompt + "\n\n注意：直接以 { 开头，以 } 结尾。"},
            ],
            temperature=0.0,
            max_tokens=900,
            json_mode=True,
        )
        profile = extract_json(retry["content"])
        if profile is None:
            raise ValueError(f"文献 {doc_id} 的抽取结果不是合法 JSON")

    verification = verify_profile(profile, context)
    # 未经原文证实的数值不进入正式字段，单独保留以便审计
    profile["reported_results_unverified"] = verification["unverified_results"]
    profile["reported_results"] = verification["verified_results"]

    return PaperProfile(
        doc_id=doc_id,
        title=title,
        year=year,
        profile=profile,
        raw_output=out["content"][:500],
        parse_ok=True,
        latency_s=out["latency_s"],
        verification=verification,
    )


def build_comparison_table(profiles: list[PaperProfile]) -> list[dict]:
    """确定性拼装对比表，不做任何模型推断。"""
    return [p.to_row() for p in profiles]


def build_comparison_prompt(profiles: list[PaperProfile]) -> str:
    rows = json.dumps(build_comparison_table(profiles), ensure_ascii=False, indent=2)
    return f"""下面是若干篇文献的结构化抽取结果（JSON）：

{rows}

请完成两件事：
1. 比较它们在研究问题、方法、数据集、评价指标上的异同；
2. 指出哪些结果因为数据集或评价指标不同而不可直接比较。

要求：只能依据上面的 JSON 内容，不得引入外部知识；每条结论后用方括号标注依据的 doc_id，
例如 [2412.20418]。总长度不超过 400 字。"""


def summarize_comparison(llm: BaseLLM, profiles: list[PaperProfile], max_tokens: int = 500) -> dict:
    out = llm.chat(
        [
            {"role": "system", "content": "你是严谨的医学科研文献比较助手，结论必须标注 doc_id 依据。"},
            {"role": "user", "content": build_comparison_prompt(profiles)},
        ],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    cited = sorted(set(re.findall(r"\[(\d{4}\.\d{4,5})\]", out["content"])))
    return {"summary": out["content"], "cited_doc_ids": cited, "latency_s": out["latency_s"]}
