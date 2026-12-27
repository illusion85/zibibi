"""Run 2D-slice inference on one or more cases and assemble 3D prediction volumes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import ROOT, get_experiment_cfg, get_device
from datasets.lits_dataset import LiTSCaseVolumeDataset, save_prediction_nifti
from models.proposed_unet import build_model
from trainers.evaluator import predict_volume


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E5")
    ap.add_argument("--case-ids", required=True, help="comma-separated case ids, e.g. liver_100")
    ap.add_argument("--out", default="results/inference")
    ap.add_argument("--export-nifti", action="store_true")
    args = ap.parse_args()
    cfg = get_experiment_cfg(args.exp)
    tag = cfg["experiment"]
    ckpt = ROOT / "checkpoints" / tag / "best.pt"
    model = build_model(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    device = get_device(cfg["device"])
    model = model.to(device)
    ds = LiTSCaseVolumeDataset([c.strip() for c in args.case_ids.split(",")],
                               ROOT / cfg["data"]["processed_dir"], cfg)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(len(ds)):
        item = ds[i]
        pred, bnd, sps, peak = predict_volume(model, item["image"], device, cfg["train"]["amp"])
        cid = item["case_id"]
        np.savez_compressed(out_dir / f"{cid}_pred.npz", pred=pred, boundary=bnd)
        if args.export_nifti:
            save_prediction_nifti(cid, pred, item["meta"], ROOT / cfg["data"]["raw_dir"],
                                  out_dir / f"{cid}_pred.nii.gz")
        print(f"{cid}: Z={pred.shape[0]}, {sps * 1000:.1f} ms/slice, peak VRAM={peak:.0f} MB")


if __name__ == "__main__":
    main()
