# -*- coding: utf-8 -*-
"""校验评测集：结构完整性 + 每条 gold 证据是否真的存在于对应文献原文。

用法：
    python evaluation/verify_eval_set.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "evaluation" / "eval_set.jsonl"
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"

REQUIRED = {"id", "category", "expect", "question", "gold_doc_ids", "gold_keywords", "gold_points"}


def main() -> None:
    samples = [json.loads(line) for line in EVAL_SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"样本总数: {len(samples)}")

    cat = Counter(s["category"] for s in samples)
    print("类别分布:", dict(cat))
    expect = Counter(s["expect"] for s in samples)
    print("期望行为:", dict(expect))

    missing = [(s["id"], REQUIRED - set(s)) for s in samples if REQUIRED - set(s)]
    print("字段缺失:", missing or "无")

    ids = [s["id"] for s in samples]
    dup = [i for i, c in Counter(ids).items() if c > 1]
    print("重复 id:", dup or "无")

    # 证据校验
    if not CHUNKS.exists():
        print(f"缺少索引文件：{CHUNKS}")
        print("请先执行：python scripts/build_chunks.py")
        raise SystemExit(2)
    doc_text: dict[str, str] = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        doc_text[c["doc_id"]] = doc_text.get(c["doc_id"], "") + "\n" + c["text"]

    problems = []
    for s in samples:
        for doc_id in s["gold_doc_ids"]:
            if doc_id not in doc_text:
                problems.append((s["id"], f"文献 {doc_id} 不在索引中"))
        if s["gold_keywords"]:
            for kw in s["gold_keywords"]:
                if not any(kw.lower() in doc_text.get(d, "").lower() for d in s["gold_doc_ids"]):
                    problems.append((s["id"], f"关键词 '{kw}' 在标注文献中未找到"))

    print(f"\n证据校验问题: {len(problems)} 条")
    for pid, msg in problems:
        print(f"  [{pid}] {msg}")

    print("\n各条证据覆盖：")
    for s in samples:
        if s["gold_doc_ids"]:
            hits = [kw for kw in s["gold_keywords"] if any(kw.lower() in doc_text.get(d, "").lower() for d in s["gold_doc_ids"])]
            print(f"  {s['id']:4s} {s['category']:18s} docs={','.join(s['gold_doc_ids']):28s} kw命中 {len(hits)}/{len(s['gold_keywords'])}")


if __name__ == "__main__":
    main()
