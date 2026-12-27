"""Surface distance metrics (HD95) computed with true physical voxel spacing."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _surface_distance_stats(pred: np.ndarray, gt: np.ndarray, spacing_mm) -> dict:
    """Return directed 95th percentile surface distances in mm, using physical spacing."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    if not p.any() and not g.any():
        return {"hd95": 0.0, "p_to_g": 0.0, "g_to_p": 0.0, "empty": "both"}
    if not p.any() or not g.any():
        return {"hd95": float("nan"), "p_to_g": float("nan"), "g_to_p": float("nan"),
                "empty": "pred" if not p.any() else "gt"}
    sp = np.asarray(spacing_mm, dtype=np.float64)
    # EDT from complement of surface gives distance to nearest surface voxel
    dist_to_gt = ndimage.distance_transform_edt(~g, sampling=sp)
    dist_to_pred = ndimage.distance_transform_edt(~p, sampling=sp)
    p_surf = p & (~ndimage.binary_erosion(p))
    g_surf = g & (~ndimage.binary_erosion(g))
    if not p_surf.any():
        p_surf = p
    if not g_surf.any():
        g_surf = g
    d_pg = float(np.percentile(dist_to_gt[p_surf], 95))
    d_gp = float(np.percentile(dist_to_pred[g_surf], 95))
    return {"hd95": max(d_pg, d_gp), "p_to_g": d_pg, "g_to_p": d_gp, "empty": "none"}


def hd95(pred: np.ndarray, gt: np.ndarray, spacing_mm) -> float:
    return _surface_distance_stats(pred, gt, spacing_mm)["hd95"]


def aggregate_hd95(values: list[float]) -> dict:
    v = np.array(values, dtype=np.float64)
    valid = v[~np.isnan(v)]
    return {
        "hd95_mean_mm": float(valid.mean()) if len(valid) else float("nan"),
        "hd95_std_mm": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
        "hd95_median_mm": float(np.median(valid)) if len(valid) else float("nan"),
        "hd95_n_valid": int(len(valid)),
        "hd95_n_nan": int(len(v) - len(valid)),
    }
