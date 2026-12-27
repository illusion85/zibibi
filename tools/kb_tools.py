# -*- coding: utf-8 -*-
"""科研工具实现：知识库检索、文献详情、结构化抽取、跨文献对比、指标计算。"""
from __future__ import annotations

from statistics import mean

from core.config import settings
from core.llm_client import get_llm
from rag.compare import build_comparison_table, collect_paper_context, extract_profile, summarize_comparison
from rag.embedding import OllamaEmbedder
from rag.retriever import HybridRetriever
from tools.registry import register

_RETRIEVER: HybridRetriever | None = None
_PROFILES: dict[str, dict] = {}


def get_retriever() -> HybridRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HybridRetriever(settings.index_dir, embedder=OllamaEmbedder(model=settings.embed_model))
    return _RETRIEVER


@register(
    name="search_knowledge_base",
    description="在本地文献知识库中检索与问题最相关的原文片段，返回文献标题、页码与片段内容。",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索问题或关键词"},
            "top_k": {"type": "integer", "description": "返回片段数量，默认 5"},
        },
        "required": ["query"],
    },
)
def search_knowledge_base(query: str, top_k: int = 5) -> dict:
    hits = get_retriever().search(query, recall_k=settings.recall_k, top_k=top_k)
    return {
        "query": query,
        "hits": [
            {
                "doc_id": h["doc_id"],
                "title": h["title"],
                "page": h["page_start"],
                "section": h["section"],
                "dense_score": h["dense_score"],
                "text": h["text"][:400],
            }
            for h in hits
        ],
    }


@register(
    name="get_paper_detail",
    description="获取某篇文献的元信息与章节分布，用于确认该文献是否在知识库中。",
    parameters={
        "type": "object",
        "properties": {"doc_id": {"type": "string", "description": "文献 arXiv 编号，如 2412.20418"}},
        "required": ["doc_id"],
    },
)
def get_paper_detail(doc_id: str) -> dict:
    chunks = get_retriever().chunks
    own = [c for c in chunks if c["doc_id"] == doc_id]
    if not own:
        return {"found": False, "doc_id": doc_id}
    sections: dict[str, int] = {}
    for c in own:
        sections[c["section"]] = sections.get(c["section"], 0) + 1
    return {
        "found": True,
        "doc_id": doc_id,
        "title": own[0]["title"],
        "year": own[0].get("year"),
        "pages": max(c["page_end"] for c in own),
        "chunk_count": len(own),
        "sections": sections,
    }


@register(
    name="extract_paper_profile",
    description="抽取单篇文献的结构化信息：研究问题、方法、数据集、评价指标、结果、优势与局限。",
    parameters={
        "type": "object",
        "properties": {"doc_id": {"type": "string", "description": "文献 arXiv 编号"}},
        "required": ["doc_id"],
    },
)
def extract_paper_profile(doc_id: str) -> dict:
    if doc_id in _PROFILES:
        return _PROFILES[doc_id]
    chunks = get_retriever().chunks
    profile = extract_profile(get_llm(), chunks, doc_id)
    data = profile.to_row()
    data["latency_s"] = profile.latency_s
    _PROFILES[doc_id] = data
    return data


@register(
    name="compare_papers",
    description="比较多篇文献的技术路线与实验设置，输出结构化对比表与差异说明。",
    parameters={
        "type": "object",
        "properties": {
            "doc_ids": {"type": "array", "items": {"type": "string"}, "description": "待比较的文献编号列表"},
        },
        "required": ["doc_ids"],
    },
)
def compare_papers(doc_ids: list[str]) -> dict:
    from rag.compare import PaperProfile

    if len(doc_ids) < 2:
        raise ValueError("compare_papers 至少需要 2 篇文献")
    profiles = []
    for doc_id in doc_ids:
        data = extract_paper_profile(doc_id)
        profiles.append(
            PaperProfile(
                doc_id=data["doc_id"],
                title=data["title"],
                year=str(data.get("year", "n.d.")),
                profile={k: data.get(k) for k in data if k not in ("doc_id", "title", "year", "latency_s")},
                parse_ok=True,
            )
        )
    summary = summarize_comparison(get_llm(), profiles)
    return {"table": build_comparison_table(profiles), "summary": summary["summary"], "cited": summary["cited_doc_ids"]}


@register(
    name="compute_metric",
    description="对数值列表做确定性统计计算（均值、最大、最小、提升比例、差值），用于避免模型心算错误。",
    parameters={
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": "number"}, "description": "数值列表"},
            "operation": {
                "type": "string",
                "description": "操作类型：mean / max / min / diff / pct_increase",
            },
        },
        "required": ["values", "operation"],
    },
)
def compute_metric(values: list[float], operation: str) -> dict:
    if not values:
        raise ValueError("values 不能为空")
    values = [float(v) for v in values]
    if operation == "mean":
        result = mean(values)
    elif operation == "max":
        result = max(values)
    elif operation == "min":
        result = min(values)
    elif operation == "diff":
        if len(values) < 2:
            raise ValueError("diff 需要至少两个数值")
        result = values[0] - values[1]
    elif operation == "pct_increase":
        if len(values) < 2 or values[1] == 0:
            raise ValueError("pct_increase 需要两个数值且第二个不为 0")
        result = (values[0] - values[1]) / values[1] * 100
    else:
        raise ValueError(f"不支持的操作: {operation}")
    return {"values": values, "operation": operation, "result": round(result, 4)}
