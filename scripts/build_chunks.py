# -*- coding: utf-8 -*-
"""批量解析文献并生成分块语料与统计。

用法：
    python scripts/build_chunks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.parse_pdf import chunk_document, parse_pdf  # noqa: E402

MANIFEST = ROOT / "data" / "manifest" / "papers.json"
OUT_CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
OUT_STATS = ROOT / "data" / "processed" / "corpus_stats.json"


def main() -> None:
    papers = json.loads(MANIFEST.read_text(encoding="utf-8"))
    OUT_CHUNKS.parent.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []
    per_doc: list[dict] = []
    failures: list[dict] = []

    for p in papers:
        pdf_path = ROOT / p["local_pdf"]
        if not pdf_path.exists():
            failures.append({"doc_id": p["doc_id"], "reason": "pdf_missing"})
            continue
        try:
            parsed = parse_pdf(pdf_path, p["doc_id"], p["title"], p["published"][:4])
            chunks = chunk_document(parsed)
            if not chunks:
                failures.append({"doc_id": p["doc_id"], "reason": "no_chunks"})
                continue
            for c in chunks:
                c["topic"] = p.get("topic", "")
                c["abs_url"] = p.get("abs_url", "")
            all_chunks.extend(chunks)
            per_doc.append(
                {
                    "doc_id": p["doc_id"],
                    "title": p["title"],
                    "topic": p.get("topic", ""),
                    **parsed.stats,
                    "chunks": len(chunks),
                }
            )
            print(f"[OK] {p['doc_id']} pages={parsed.stats['pages']:3d} chars={parsed.stats['chars']:6d} chunks={len(chunks):3d} {p['title'][:50]}")
        except Exception as exc:  # noqa: BLE001
            failures.append({"doc_id": p["doc_id"], "reason": f"parse_error: {exc}"})
            print(f"[FAIL] {p['doc_id']} {exc}")

    with OUT_CHUNKS.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    section_counts: dict[str, int] = {}
    for c in all_chunks:
        section_counts[c["section"]] = section_counts.get(c["section"], 0) + 1

    stats = {
        "papers_in_manifest": len(papers),
        "papers_parsed": len(per_doc),
        "papers_failed": len(failures),
        "total_chunks": len(all_chunks),
        "total_chars": sum(c["n_chars"] for c in all_chunks),
        "avg_chunk_chars": round(sum(c["n_chars"] for c in all_chunks) / max(len(all_chunks), 1), 1),
        "section_distribution": dict(sorted(section_counts.items(), key=lambda kv: -kv[1])),
        "references_detected": sum(1 for d in per_doc if d["references_detected"]),
        "failures": failures,
        "per_doc": sorted(per_doc, key=lambda d: -d["chunks"]),
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总 ===")
    print(f"清单文献 {stats['papers_in_manifest']} 篇，成功解析 {stats['papers_parsed']} 篇，失败 {stats['papers_failed']} 篇")
    print(f"chunk 总数 {stats['total_chunks']}，总字符 {stats['total_chars']}，平均块长 {stats['avg_chunk_chars']}")
    print(f"检出参考文献区 {stats['references_detected']} 篇")
    print(f"章节分布: {stats['section_distribution']}")


if __name__ == "__main__":
    main()
