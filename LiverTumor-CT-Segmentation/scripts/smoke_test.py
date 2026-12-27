"""Quick synthetic + real-file smoke test for all core modules (no fabricated metrics)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ROOT, get_experiment_cfg, load_config
from datasets.lits_dataset import tumor_boundary_from_label
from datasets.preprocessing import preprocess_case
from losses.combined_loss import build_loss
from metrics.lesion_metrics import lesion_metrics_case
from metrics.segmentation_metrics import aggregate_overlap, case_overlap_metrics
from metrics.surface_metrics import hd95
from models.proposed_unet import build_model

cfg = load_config("configs/base.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# 1) Models + losses
for exp in ("E1", "E2", "E3", "E4", "E5"):
    c = get_experiment_cfg(exp)
    m = build_model(c).to(device)
    crit = build_loss(c)
    x = torch.rand(2, 1, 256, 256, device=device)
    y = torch.randint(0, 3, (2, 256, 256), device=device)
    b = (y == 2).float()
    t0 = time.time()
    out = m(x)
    loss = crit(out, y, b)
    loss.backward()
    torch.cuda.synchronize() if device.type == "cuda" else None
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{exp}: params={n:,}, loss={loss.item():.4f}, fwd+bwd={time.time() - t0:.3f}s")

# 2) Metrics on synthetic masks (unit test only, not reported as results)
gt = np.zeros((20, 64, 64), dtype=np.uint8)
gt[4:14, 20:44, 20:44] = 1
gt[7:11, 28:36, 28:36] = 2
pred = gt.copy()
pred[7:9, 28:36, 28:36] = 1
sp = (0.7, 0.7, 1.0)
ov = case_overlap_metrics(pred, gt)
print("synthetic tumor dice:", ov["tumor"]["dice"], "hd95:", hd95(pred == 2, gt == 2, sp))
lm = lesion_metrics_case(pred == 2, gt == 2, sp)
print("synthetic lesion recall:", lm["lesion_recall"], "n_gt:", lm["n_gt_lesions"])
print("aggregate:", {k: round(v, 4) for k, v in aggregate_overlap([ov]).items() if "dice_mean" in k})
print("boundary nonzero:", int(tumor_boundary_from_label(gt, 2).sum()))

# 3) Real preprocessed case test (if any downloaded)
raw = ROOT / "data" / "raw" / "imagesTr"
lab = ROOT / "data" / "raw" / "labelsTr"
cases = sorted(p.name for p in lab.glob("*.nii.gz")) if lab.exists() else []
if cases:
    fn = cases[0]
    payload, meta = preprocess_case(raw / fn, lab / fn, fn.split(".")[0], cfg)
    print("REAL CASE:", meta["case_id"], "shape:", payload["images"].shape, "orient:", meta["orientation"],
          "spacing:", meta["spacing_orig"], "tumor_cm3:", meta["tumor_volume_cm3"])
    assert set(np.unique(payload["labels"])).issubset({0, 1, 2})
print("SMOKE TEST PASSED")
