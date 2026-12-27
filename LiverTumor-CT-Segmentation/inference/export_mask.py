"""Export a predicted ROI mask back into the original CT NIfTI coordinate space."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import ROOT
from datasets.lits_dataset import save_prediction_nifti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="path to *_pred.npz with key 'pred'")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pred = np.load(args.pred, allow_pickle=False)["pred"]
    meta = json.loads((ROOT / "data" / "processed" / f"{args.case_id}.json").read_text(encoding="utf-8"))
    save_prediction_nifti(args.case_id, pred, meta, ROOT / "data" / "raw", args.out)
    print(f"Exported {args.out} in original CT grid {meta['shape_orig']}, affine preserved")


if __name__ == "__main__":
    main()
