"""Case-level inference, full metric computation and prediction export."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from config import ROOT, get_device, save_json
from datasets.lits_dataset import LiTSCaseVolumeDataset, save_prediction_nifti
from metrics.lesion_metrics import aggregate_lesion_metrics, lesion_metrics_case
from metrics.segmentation_metrics import aggregate_overlap, case_overlap_metrics
from metrics.surface_metrics import aggregate_hd95, hd95


@torch.no_grad()
def predict_volume(model: torch.nn.Module, image: torch.Tensor, device: torch.device,
                   amp: bool = True) -> tuple[np.ndarray, np.ndarray, float, float]:
    """image: (1, Z, H, W). Returns (pred (Z,H,W), bnd_prob (Z,H,W), sec/slice, peak_mem_MB)."""
    model.eval()
    x = image.to(device)
    Z = x.shape[1]
    preds, bnds = [], []
    t0 = time.perf_counter()
    for z in range(Z):
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            out = model(x[:, z : z + 1])
        logits = out["logits"]
        p = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
        preds.append(p)
        if "boundary_logits" in out:
            bnds.append(torch.sigmoid(out["boundary_logits"][0, 0]).cpu().numpy().astype(np.float32))
        else:
            bnds.append(np.zeros(p.shape, dtype=np.float32))
    dt = time.perf_counter() - t0
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    else:
        peak_mb = 0.0
    return np.stack(preds), np.stack(bnds), dt / max(Z, 1), peak_mb


def evaluate_cases(model, case_ids: list[str], cfg: dict, exp_tag: str,
                   split: str = "test", perturbation: str = "original",
                   out_dir: str | Path | None = None, save_nifti: bool = False) -> dict:
    device = get_device(cfg.get("device", "auto"))
    model = model.to(device)
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    dataset = LiTSCaseVolumeDataset(case_ids, proc_dir, cfg, perturbation=perturbation)
    out_dir = Path(out_dir) if out_dir else ROOT / "results" / exp_tag / f"{split}_{perturbation}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    per_case, lesion_case, hd95_liver, hd95_tumor, slice_times, case_times, peaks = [], [], [], [], [], [], []
    for i in range(len(dataset)):
        item = dataset[i]
        cid = item["case_id"]
        gt = item["mask"].numpy()
        meta = item["meta"]
        t0 = time.perf_counter()
        pred, bnd, sec_per_slice, peak_mb = predict_volume(model, item["image"], device, cfg["train"]["amp"])
        case_dt = time.perf_counter() - t0
        slice_times.append(sec_per_slice)
        case_times.append(case_dt)
        peaks.append(peak_mb)
        sp = meta["spacing_crop"]
        ov = case_overlap_metrics(pred, gt)
        h_l = hd95(pred == 1, gt == 1, sp) if cfg["eval"]["hd95_enabled"] else float("nan")
        h_t = hd95(pred == 2, gt == 2, sp) if cfg["eval"]["hd95_enabled"] else float("nan")
        hd95_liver.append(h_l)
        hd95_tumor.append(h_t)
        lm = lesion_metrics_case(pred == 2, gt == 2, sp,
                                 cfg["eval"]["lesion_match_centroid_mm"],
                                 cfg["eval"]["small_lesion_volume_cm3"])
        lesion_case.append(lm)
        rec = {
            "case_id": cid,
            "liver": ov["liver"], "tumor": ov["tumor"],
            "macro_dice": ov["macro_dice"], "micro_dice": ov["micro_dice"],
            "hd95_liver_mm": h_l, "hd95_tumor_mm": h_t,
            "lesion_recall": lm["lesion_recall"], "n_gt_lesions": lm["n_gt_lesions"],
            "n_matched": lm["n_matched"], "n_slices": int(pred.shape[0]),
            "sec_per_slice": sec_per_slice, "case_infer_sec": case_dt,
            "tumor_volume_gt_cm3": meta["tumor_volume_cm3"],
            "has_tumor": meta["has_tumor"],
        }
        per_case.append(rec)
        np.savez_compressed(pred_dir / f"{cid}.npz", pred=pred.astype(np.uint8), boundary=bnd.astype(np.float32))
        if save_nifti:
            save_prediction_nifti(cid, pred, meta, raw_dir, pred_dir / f"{cid}_pred.nii.gz")
        print(f"  [{i + 1}/{len(dataset)}] {cid}: tumorDice={ov['tumor']['dice']:.4f} "
              f"recall={ov['tumor']['recall']:.4f} HD95={h_t:.2f}mm lesion={lm['n_matched']}/{lm['n_gt_lesions']}",
              flush=True)

    summary = {
        "exp_tag": exp_tag, "split": split, "perturbation": perturbation,
        "n_cases": len(case_ids),
        "overlap": aggregate_overlap(per_case),
        "hd95_liver": aggregate_hd95(hd95_liver),
        "hd95_tumor": aggregate_hd95(hd95_tumor),
        "lesions": aggregate_lesion_metrics(lesion_case),
        "efficiency": {
            "sec_per_slice_mean": float(np.mean(slice_times)),
            "sec_per_slice_std": float(np.std(slice_times)),
            "case_infer_sec_mean": float(np.mean(case_times)),
            "case_infer_sec_std": float(np.std(case_times)),
            "peak_gpu_mem_mb": float(np.max(peaks)) if peaks else 0.0,
            "peak_gpu_mem_mean_mb": float(np.mean(peaks)) if peaks else 0.0,
        },
    }
    save_json(summary, out_dir / "summary.json")
    save_json({"per_case": per_case, "per_case_lesions": lesion_case}, out_dir / "per_case.json")
    return summary
