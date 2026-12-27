# -*- coding: utf-8 -*-
"""构建向量索引。

用法：
    python scripts/build_index.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.embedding import OllamaEmbedder  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise SystemExit("chunks.jsonl 为空，请先运行 scripts/build_chunks.py")

    embedder = OllamaEmbedder()
    print(f"待向量化 chunk: {len(chunks)}，模型: {embedder.model}")
    t0 = time.time()
    vectors = embedder.embed([c["text"] for c in chunks], batch_size=16)
    elapsed = time.time() - t0
    dim = vectors.shape[1]
    print(f"向量化完成: shape={vectors.shape}，耗时 {elapsed:.1f}s，{len(chunks)/elapsed:.1f} chunks/s")

    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    INDEX_DIR.mkdir(parents=True)
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    np.save(INDEX_DIR / "vectors.npy", vectors)
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    info = {
        "embed_model": embedder.model,
        "embed_host": embedder.host,
        "dim": dim,
        "num_chunks": len(chunks),
        "num_docs": len({c["doc_id"] for c in chunks}),
        "index_type": "IndexFlatIP",
        "build_seconds": round(elapsed, 1),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    (INDEX_DIR / "build_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"索引已写入 {INDEX_DIR}")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
