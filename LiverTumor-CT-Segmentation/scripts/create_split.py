"""Patient-level train/val/test split (70/15/15) with fixed seed and leakage assertion."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config import ROOT, load_config, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    summary = json.loads((proc_dir / "summary.json").read_text(encoding="utf-8"))
    cases = sorted(summary, key=lambda x: x["case_id"])

    # Stratify by tumor presence so all splits contain both tumor-positive and negative cases
    rng = np.random.default_rng(seed)
    pos = [c["case_id"] for c in cases if c["has_tumor"]]
    neg = [c["case_id"] for c in cases if not c["has_tumor"]]
    rng.shuffle(pos)
    rng.shuffle(neg)
    r_tr, r_va = cfg["data"]["split_ratios"][:2]

    def _split(items):
        n = len(items)
        n_tr = int(round(n * r_tr))
        n_va = int(round(n * r_va))
        return items[:n_tr], items[n_tr : n_tr + n_va], items[n_tr + n_va :]

    tr_p, va_p, te_p = _split(pos)
    tr_n, va_n, te_n = _split(neg)
    splits = {
        "train": sorted(tr_p + tr_n),
        "val": sorted(va_p + va_n),
        "test": sorted(te_p + te_n),
    }
    # Enforce exact 92/19/20 when the full 131 cases are available
    if len(cases) == 131:
        all_ids = sorted([c["case_id"] for c in cases])
        need = [92, 19, 20]
        cur = [len(splits[k]) for k in ("train", "val", "test")]
        if cur != need:
            ordered = [x for k in ("train", "val", "test") for x in splits[k]]
            splits = {
                "train": sorted(ordered[:92]),
                "val": sorted(ordered[92:111]),
                "test": sorted(ordered[111:]),
            }
    assert len(set(splits["train"]) & set(splits["val"])) == 0
    assert len(set(splits["train"]) & set(splits["test"])) == 0
    assert len(set(splits["val"]) & set(splits["test"])) == 0
    assert sum(len(v) for v in splits.values()) == len(cases)

    payload = {
        "seed": seed,
        "split_rule": "patient-level stratified (case_id), no patient appears in two splits",
        "n_total": len(cases),
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
        "case_meta": {c["case_id"]: c for c in cases},
    }
    out = ROOT / cfg["data"]["split_file"]
    save_json(payload, out)
    print(f"Saved {out}: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    for k, ids in splits.items():
        nt = sum(1 for x in ids if x in set(pos))
        print(f"  {k}: {len(ids)} cases, {nt} tumor-positive")


if __name__ == "__main__":
    main()
