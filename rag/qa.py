# -*- coding: utf-8 -*-
"""可溯源问答服务：检索 → 拒答判定 → 生成 → 引用校验。

三层拒答（对应设计文档 4.4）：
1. 检索层：最高稠密相似度低于阈值，直接拒答，不调用大模型；
2. 提示层：提示词强制"资料不足即拒答"；
3. 校验层：回答无有效引用编号时标记为"未溯源"。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from core.config import settings
from core.llm_client import BaseLLM, get_llm
from core.prompts import REFUSAL_TEXT, build_qa_messages
from rag.embedding import OllamaEmbedder
from rag.retriever import HybridRetriever

CITATION_RE = re.compile(r"\[(\d{1,2})\]")
DOC_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})\b")
REFUSAL_HINTS = ("资料不足", "无法回答", "没有相关", "未提及", "无法确定")

SECTION_PRIORITY = {"abstract": 0, "front": 1, "method": 2, "experiment": 3, "results": 4, "conclusion": 5}


def route_by_doc_id(question: str, chunks: list[dict], per_doc: int = 2) -> tuple[list[dict], list[str]]:
    """若问题中出现文献编号（如 2412.20418），直接取该文献的代表性片段。

    稠密检索按语义相似度排序，文献编号本身没有语义，因此"按编号提问"时
    目标文献可能完全不被召回；这里用结构化路由补齐。
    """
    found = [d for d in DOC_ID_RE.findall(question) if any(c["doc_id"] == d for c in chunks)]
    if not found:
        return [], []
    routed = []
    for doc_id in dict.fromkeys(found):
        own = [c for c in chunks if c["doc_id"] == doc_id]
        own.sort(key=lambda c: (SECTION_PRIORITY.get(c["section"], 9), c["page_start"]))
        for c in own[:per_doc]:
            routed.append({**c, "dense_score": c.get("dense_score", 0.0), "rrf_score": 0.0, "source": "doc_id_route"})
    return routed, list(dict.fromkeys(found))


@dataclass
class QAResult:
    question: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    citations: list[dict] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    unsupported: bool = False
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    prompt_version: str = "P2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "citations": self.citations,
            "unsupported": self.unsupported,
            "latency_s": self.latency_s,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "backend": self.backend,
            "prompt_version": self.prompt_version,
            "retrieved": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "page": c["page_start"],
                    "section": c["section"],
                    "dense_score": c["dense_score"],
                    "rrf_score": c["rrf_score"],
                }
                for c in self.retrieved
            ],
        }


class QAService:
    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm: BaseLLM | None = None,
        threshold: float | None = None,
    ):
        self.retriever = retriever or HybridRetriever(
            settings.index_dir, embedder=OllamaEmbedder(model=settings.embed_model)
        )
        self.llm = llm or get_llm()
        self.threshold = settings.dense_threshold if threshold is None else threshold

    def answer(
        self,
        question: str,
        top_k: int | None = None,
        prompt_version: str = "P2",
        use_retrieval: bool = True,
        history: list[dict] | None = None,
        max_tokens: int = 400,
    ) -> QAResult:
        top_k = top_k or settings.top_k
        chunks: list[dict] = []
        routed: list[dict] = []
        if use_retrieval:
            routed, routed_docs = route_by_doc_id(question, self.retriever.chunks)
            chunks = self.retriever.search(question, recall_k=settings.recall_k, top_k=top_k)
            if routed:
                seen = {c["chunk_id"] for c in chunks}
                chunks = [c for c in routed if c["chunk_id"] not in seen] + chunks
                chunks = chunks[: top_k + len(routed)]
            best_dense = max((c["dense_score"] for c in chunks), default=0.0)
            # 有编号路由结果时不因相似度低而拒答，交由模型依据原文判断
            if (not chunks or best_dense < self.threshold) and not routed:
                return QAResult(
                    question=question,
                    answer=REFUSAL_TEXT,
                    refused=True,
                    refusal_reason=f"检索最高相似度 {best_dense:.3f} 低于阈值 {self.threshold}",
                    retrieved=chunks,
                    backend=self.llm.name,
                    prompt_version=prompt_version,
                )

        messages = build_qa_messages(question, chunks, version=prompt_version, history=history)
        out = self.llm.chat(messages, temperature=0.2, max_tokens=max_tokens)
        answer = out["content"]

        refused_by_model = any(h in answer[:60] for h in REFUSAL_HINTS)
        cited = sorted({int(n) for n in CITATION_RE.findall(answer)})
        citations = [
            {
                "index": n,
                "chunk_id": chunks[n - 1]["chunk_id"],
                "doc_id": chunks[n - 1]["doc_id"],
                "title": chunks[n - 1]["title"],
                "page": chunks[n - 1]["page_start"],
                "section": chunks[n - 1]["section"],
            }
            for n in cited
            if 1 <= n <= len(chunks)
        ]
        unsupported = (not refused_by_model) and len(citations) == 0

        return QAResult(
            question=question,
            answer=answer,
            refused=refused_by_model,
            refusal_reason="模型判定资料不足" if refused_by_model else "",
            citations=citations,
            retrieved=chunks,
            unsupported=unsupported,
            latency_s=out["latency_s"],
            prompt_tokens=out["prompt_tokens"],
            completion_tokens=out["completion_tokens"],
            backend=out["backend"],
            prompt_version=prompt_version,
        )
