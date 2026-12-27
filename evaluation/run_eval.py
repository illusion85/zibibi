# -*- coding: utf-8 -*-
"""A/B/C 三组对照评测。

用法：
    python evaluation/run_eval.py                # 全量 32 条 × 3 组
    python evaluation/run_eval.py --limit 4      # 冒烟测试
    python evaluation/run_eval.py --configs A C  # 只跑部分配置
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import settings  # noqa: E402
from rag.qa import QAService  # noqa: E402

EVAL_SET = ROOT / "evaluation" / "eval_set.jsonl"
OUT_DIR = ROOT / "evaluation" / "results"

CONFIGS = {
    "A": {"label": "A 无RAG基线", "use_retrieval": False, "prompt": "P1", "threshold": 0.0,
          "desc": "不检索，直接由大模型回答，无引用与拒答约束"},
    "B": {"label": "B RAG+基础提示词", "use_retrieval": True, "prompt": "P1", "threshold": 0.0,
          "desc": "有检索，但提示词不强制引用，也不做相似度拒答"},
    "C": {"label": "C 完整系统", "use_retrieval": True, "prompt": "P2", "threshold": settings.dense_threshold,
          "desc": "混合检索 + 约束提示词 + 三层拒答 + 引用校验"},
}

NUM_RE = re.compile(r"\d+(?:\.\d+)?")
SENT_SPLIT = re.compile(r"[。！？\n]+")
CITE_RE = re.compile(r"\[(\d{1,2})\]")


def load_samples(limit: int | None) -> list[dict]:
    samples = [json.loads(line) for line in EVAL_SET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return samples[:limit] if limit else samples


def score_sample(sample: dict, result, use_retrieval: bool) -> dict:
    answer = result.answer or ""
    gold_docs = set(sample.get("gold_doc_ids") or [])
    retrieved_docs = {r["doc_id"] for r in result.retrieved}

    recall = None
    if gold_docs and use_retrieval:
        recall = len(gold_docs & retrieved_docs) / len(gold_docs)

    coverage = None
    if sample["expect"] == "answer" and sample.get("gold_points") and not result.refused:
        low = answer.lower()
        coverage = sum(1 for p in sample["gold_points"] if p.lower() in low) / len(sample["gold_points"])

    sentences = [s.strip() for s in SENT_SPLIT.split(answer) if len(s.strip()) >= 8]
    cite_ratio = (
        sum(1 for s in sentences if CITE_RE.search(s)) / len(sentences) if sentences else 0.0
    )

    # 数值级归因：回答中的数字能否在检索片段中找到
    numeric_ok = None
    if use_retrieval and result.retrieved:
        chunx_text = "\n".join(r["text"] for r in result.retrieved)
        nums = NUM_RE.findall(answer)
        if nums:
            numeric_ok = sum(1 for n in nums if n in chunx_text) / len(nums)

    return {
        "id": sample["id"],
        "category": sample["category"],
        "expect": sample["expect"],
        "question": sample["question"],
        "answer": answer,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "unsupported": result.unsupported,
        "recall": recall,
        "coverage": coverage,
        "cite_ratio": round(cite_ratio, 3),
        "numeric_grounding": None if numeric_ok is None else round(numeric_ok, 3),
        "latency_s": result.latency_s,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cited_docs": [c["doc_id"] for c in result.citations],
        "retrieved_docs": sorted(retrieved_docs),
    }


def aggregate(rows: list[dict], cfg: dict) -> dict:
    answer_rows = [r for r in rows if r["expect"] == "answer"]
    refuse_rows = [r for r in rows if r["expect"] == "refuse"]

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(statistics.mean(vals), 4) if vals else None

    cov = [r["coverage"] for r in answer_rows if r["coverage"] is not None]
    lat = [r["latency_s"] for r in rows]
    p50 = round(statistics.median(lat), 2) if lat else None
    p95 = round(sorted(lat)[max(0, int(len(lat) * 0.95) - 1)], 2) if lat else None

    return {
        "config": cfg["label"],
        "desc": cfg["desc"],
        "samples": len(rows),
        "recall_at_5": mean([r["recall"] for r in rows]),
        "answer_coverage": round(statistics.mean(cov), 4) if cov else None,
        "answer_success_rate": round(sum(1 for c in cov if c >= 0.5) / len(cov), 4) if cov else None,
        "refusal_accuracy": round(sum(1 for r in refuse_rows if r["refused"]) / len(refuse_rows), 4) if refuse_rows else None,
        "cite_ratio": mean([r["cite_ratio"] for r in answer_rows]),
        "numeric_grounding": mean([r["numeric_grounding"] for r in rows]),
        "unsupported_count": sum(1 for r in rows if r["unsupported"]),
        "p50_latency_s": p50,
        "p95_latency_s": p95,
        "total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "avg_tokens": round(
            sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / max(len(rows), 1), 1
        ),
    }


def run_config(name: str, cfg: dict, samples: list[dict], qa: QAService) -> tuple[list[dict], dict]:
    qa.threshold = cfg["threshold"]
    rows = []
    t0 = time.time()
    for i, s in enumerate(samples, 1):
        history = []
        final_q = s["question"]
        if s.get("turns"):
            for t in s["turns"][:-1]:
                first = qa.answer(t, prompt_version=cfg["prompt"], use_retrieval=cfg["use_retrieval"])
                history.append({"role": "user", "content": t})
                history.append({"role": "assistant", "content": first.answer})
            final_q = s["turns"][-1]

        result = qa.answer(
            final_q,
            prompt_version=cfg["prompt"],
            use_retrieval=cfg["use_retrieval"],
            history=history or None,
            max_tokens=350,
        )
        row = score_sample(s, result, cfg["use_retrieval"])
        rows.append(row)
        print(
            f"[{name}] {i:2d}/{len(samples)} {s['id']:4s} refused={row['refused']!s:5s} "
            f"recall={row['recall']} cov={row['coverage']} {row['latency_s']}s"
        )

    summary = aggregate(rows, cfg)
    summary["wall_clock_s"] = round(time.time() - t0, 1)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = parser.parse_args()

    samples = load_samples(args.limit)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qa = QAService()

    # 预热，避免首次调用的模型加载时间污染响应时间统计
    print("预热模型……")
    qa.llm.chat([{"role": "user", "content": "你好"}], max_tokens=8)
    print("预热完成\n")

    summaries = []
    for name in args.configs:
        cfg = CONFIGS[name]
        rows, summary = run_config(name, cfg, samples, qa)
        (OUT_DIR / f"runs_{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
        )
        summaries.append(summary)
        print(f"\n{summary}\n")

    meta = {
        "backend": settings.llm_backend,
        "model": settings.local_llm_model if settings.llm_backend == "local" else settings.cloud_llm_model,
        "embed_model": settings.embed_model,
        "index_num_chunks": json.loads((settings.index_dir / "build_info.json").read_text(encoding="utf-8"))["num_chunks"],
        "samples": len(samples),
        "temperature": 0.2,
        "max_tokens": 350,
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT_DIR / "eval_summary.json").write_text(
        json.dumps({"meta": meta, "table": summaries}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("结果已写入", OUT_DIR)


if __name__ == "__main__":
    main()
