# -*- coding: utf-8 -*-
"""混合检索：FAISS 稠密召回 + BM25 稀疏召回，RRF 融合。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from rag.embedding import OllamaEmbedder

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]+")


def tokenize(text: str) -> list[str]:
    """中英混合分词：英文按词、中文按 jieba。"""
    en = [t.lower() for t in TOKEN_RE.findall(text)]
    zh = [t for t in jieba.lcut(text) if t.strip() and not re.fullmatch(r"[\W_]+", t)]
    return en + zh


class HybridRetriever:
    def __init__(self, index_dir: Path, embedder: OllamaEmbedder | None = None):
        self.index_dir = Path(index_dir)
        meta = json.loads((self.index_dir / "build_info.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.index = faiss.read_index(str(self.index_dir / "faiss.index"))
        self.chunks = [
            json.loads(line)
            for line in (self.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.embedder = embedder or OllamaEmbedder(model=meta["embed_model"])
        corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        qv = self.embedder.embed_one(query).reshape(1, -1)
        scores, idx = self.index.search(qv, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def sparse_search(self, query: str, k: int, rel_threshold: float = 0.25) -> list[tuple[int, float]]:
        """BM25 检索，并丢弃相对得分过低的命中。

        中英混合查询里常出现 "CT" 这类高频词，仅靠单词命中会把无关段落排进前列，
        因此按最高分的相对比例过滤。
        """
        scores = self.bm25.get_scores(tokenize(query))
        if len(scores) == 0:
            return []
        top = np.argsort(scores)[::-1][: min(k, len(scores))]
        max_score = float(scores[top[0]]) if len(top) else 0.0
        if max_score <= 0:
            return []
        return [(int(i), float(scores[i])) for i in top if scores[i] >= max_score * rel_threshold]

    def search(
        self,
        query: str,
        recall_k: int = 20,
        top_k: int = 5,
        rrf_k: int = 60,
        per_doc_cap: int = 2,
        sparse_weight: float = 0.7,
        use_sparse: bool | None = None,
    ) -> list[dict]:
        """先两路召回，再用加权 RRF 融合；限制单篇文献占比以避免上下文重复。

        纯中文查询在英文语料上做 BM25 会因词汇不匹配引入噪声（实测会把 dense
        排名第一的段落挤下去），因此仅当查询含多个英文技术词或整体以英文为主时
        启用稀疏通道；需要强制开关时可显式传入 use_sparse。
        """
        dense = self.dense_search(query, recall_k)
        if use_sparse is None:
            ascii_terms = [t for t in TOKEN_RE.findall(query) if len(t) >= 3]
            ascii_ratio = sum(len(t) for t in ascii_terms) / max(len(query), 1)
            use_sparse = len(ascii_terms) >= 2 or ascii_ratio > 0.5
        sparse = self.sparse_search(query, recall_k) if use_sparse else []
        fused: dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, (idx, _) in enumerate(sparse):
            fused[idx] = fused.get(idx, 0.0) + sparse_weight * 1.0 / (rrf_k + rank + 1)
        ordered = sorted(fused.items(), key=lambda kv: -kv[1])

        dense_map = dict(dense)
        picked: list[tuple[int, float]] = []
        doc_count: dict[str, int] = {}
        for idx, score in ordered:
            doc_id = self.chunks[idx]["doc_id"]
            if doc_count.get(doc_id, 0) >= per_doc_cap:
                continue
            doc_count[doc_id] = doc_count.get(doc_id, 0) + 1
            picked.append((idx, score))
            if len(picked) >= top_k:
                break

        return [
            {
                **self.chunks[idx],
                "rrf_score": round(score, 6),
                "dense_score": round(dense_map.get(idx, 0.0), 6),
            }
            for idx, score in picked
        ]
