# -*- coding: utf-8 -*-
"""按主题从 arXiv 采集开放获取文献，下载 PDF 并生成可追溯清单。

用法：
    python scripts/collect_corpus.py --per-topic 5 --max-papers 30

输出：
    data/raw_pdfs/<doc_id>.pdf     原始 PDF（不入 Git）
    data/manifest/papers.json      文献清单（入 Git，含来源与许可）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "raw_pdfs"
MANIFEST = ROOT / "data" / "manifest" / "papers.json"

API = "http://export.arxiv.org/api/query"
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

# 主题与检索式：对应知识库的七个方向
TOPICS = {
    "liver_tumor_segmentation": 'all:"liver tumor" AND all:segmentation AND all:CT',
    "liver_ct_registration": 'all:liver AND all:registration AND all:CT',
    "multimodal_liver": 'all:liver AND all:segmentation AND all:multimodal',
    "mixed_reality_navigation": 'all:"mixed reality" AND all:"surgical navigation"',
    "liver_3d_reconstruction": 'all:liver AND all:"3D reconstruction" AND all:CT',
    "ai_liver_diagnosis": 'all:"liver tumor" AND all:"deep learning"',
}


def normalize_id(entry_id: str) -> str:
    """http://arxiv.org/abs/2205.13199v1 -> 2205.13199"""
    tail = entry_id.rsplit("/", 1)[-1]
    return re.sub(r"v\d+$", "", tail)


def query_arxiv(query: str, max_results: int) -> list[dict]:
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    resp = requests.get(API, params=params, timeout=60)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    out = []
    for e in root.findall("a:entry", NS):
        entry_id = e.find("a:id", NS).text.strip()
        pdf_url = ""
        for link in e.findall("a:link", NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href")
        license_el = e.find("arxiv:license", NS)
        out.append(
            {
                "doc_id": normalize_id(entry_id),
                "title": " ".join(e.find("a:title", NS).text.split()),
                "authors": [a.find("a:name", NS).text.strip() for a in e.findall("a:author", NS)],
                "published": e.find("a:published", NS).text[:10],
                "updated": e.find("a:updated", NS).text[:10],
                "abs_url": entry_id,
                "pdf_url": pdf_url,
                "license": license_el.get("href") if license_el is not None else "unknown",
                "abstract": " ".join(e.find("a:summary", NS).text.split()),
            }
        )
    return out


def download_pdf(url: str, dest: Path) -> tuple[str, int, str]:
    """返回 (状态, 字节数, sha256)。"""
    try:
        resp = requests.get(url, timeout=120, headers={"User-Agent": "HepatoResearch-AI/0.1 (course project)"})
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            return "not_pdf", 0, ""
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        digest = hashlib.sha256(resp.content).hexdigest()
        return "ok", len(resp.content), digest
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}", 0, ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-topic", type=int, default=5)
    parser.add_argument("--max-papers", type=int, default=30)
    args = parser.parse_args()

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if MANIFEST.exists():
        for p in json.loads(MANIFEST.read_text(encoding="utf-8")):
            existing[p["doc_id"]] = p

    collected: dict[str, dict] = {}
    for topic, query in TOPICS.items():
        try:
            results = query_arxiv(query, args.per_topic)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 主题 {topic} 查询失败: {exc}")
            continue
        added = 0
        for item in results:
            if item["doc_id"] in collected:
                continue
            item["topic"] = topic
            collected[item["doc_id"]] = item
            added += 1
        print(f"[INFO] 主题 {topic}: 命中 {len(results)} 条，新增 {added} 条")
        time.sleep(3)

    papers = []
    for doc_id, item in list(collected.items())[: args.max_papers]:
        dest = PDF_DIR / f"{doc_id}.pdf"
        if dest.exists() and dest.stat().st_size > 1000:
            status, size, digest = "cached", dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest()
        else:
            status, size, digest = download_pdf(item["pdf_url"], dest)
            time.sleep(1)
        item.update(
            {
                "local_pdf": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "download_status": status,
                "bytes": size,
                "sha256": digest,
                "retrieved_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
        )
        papers.append(item)
        print(f"[{status:>6}] {doc_id} {size/1024:8.1f} KB  {item['title'][:60]}")

    for p in existing.values():
        if p["doc_id"] not in collected:
            papers.append(p)

    MANIFEST.write_text(json.dumps(papers, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for p in papers if p["download_status"] in ("ok", "cached"))
    print(f"\n清单已写入 {MANIFEST}")
    print(f"总记录 {len(papers)} 条，PDF 可用 {ok} 条")


if __name__ == "__main__":
    main()
