"""Lesion-level detection and matching metrics (3D connected components).

Matching rule (explicit, not pixel-level recall):
  - Extract 3D 26-connected components from GT tumor (label 2) and predicted tumor.
  - Compute component volume (cm^3) and physical centroid (mm) using voxel spacing.
  - Greedily match GT->pred lesion pairs by ascending centroid distance, requiring
    centroid distance <= centroid_mm AND non-zero voxel overlap (Dice > 0).
  - Lesion Recall = matched GT lesions / total GT lesions.
  - Lesion Precision = matched pred lesions / total pred lesions.
Small-lesion grouping threshold (1 cm^3) is exploratory only, not a clinical criterion.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .segmentation_metrics import binary_overlap
from .surface_metrics import _surface_distance_stats

STRUCT26 = np.ones((3, 3, 3), dtype=np.uint8)


def connected_lesions(mask: np.ndarray, spacing_mm) -> list[dict]:
    lab, n = ndimage.label(mask.astype(bool), structure=STRUCT26)
    sp = np.asarray(spacing_mm, dtype=np.float64)
    voxel_cm3 = float(np.prod(sp)) / 1000.0
    out = []
    for i in range(1, n + 1):
        coords = np.argwhere(lab == i)
        if len(coords) == 0:
            continue
        out.append({
            "id": i,
            "voxels": int(len(coords)),
            "volume_cm3": len(coords) * voxel_cm3,
            "centroid_mm": (coords.mean(axis=0) * sp).tolist(),
            "coords": coords,
        })
    return out


def match_lesions(gt_lesions: list[dict], pred_lesions: list[dict],
                  centroid_mm: float = 12.0) -> list[tuple[int, int, float]]:
    pairs = []
    for gi, g in enumerate(gt_lesions):
        for pi, p in enumerate(pred_lesions):
            dist = float(np.linalg.norm(np.array(g["centroid_mm"]) - np.array(p["centroid_mm"])))
            if dist <= centroid_mm:
                pairs.append((dist, gi, pi))
    pairs.sort(key=lambda x: x[0])
    used_g, used_p, matched = set(), set(), []
    for dist, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, dist))
    return matched


def lesion_metrics_case(pred_tumor: np.ndarray, gt_tumor: np.ndarray,
                        spacing_mm, centroid_mm: float = 12.0,
                        small_threshold_cm3: float = 1.0) -> dict:
    gt_l = connected_lesions(gt_tumor, spacing_mm)
    pr_l = connected_lesions(pred_tumor, spacing_mm)
    matched = match_lesions(gt_l, pr_l, centroid_mm)
    gt_matched = {g for g, _, _ in matched}
    pr_matched = {p for _, p, _ in matched}

    per_lesion = []
    for g, p, dist in matched:
        gm = np.zeros(gt_tumor.shape, dtype=bool)
        pm = np.zeros(pred_tumor.shape, dtype=bool)
        gm[gt_l[g]["coords"][:, 0], gt_l[g]["coords"][:, 1], gt_l[g]["coords"][:, 2]] = True
        pm[pr_l[p]["coords"][:, 0], pr_l[p]["coords"][:, 1], pr_l[p]["coords"][:, 2]] = True
        ov = binary_overlap(pm, gm)
        surf = _surface_distance_stats(pm, gm, spacing_mm)
        per_lesion.append({
            "gt_volume_cm3": gt_l[g]["volume_cm3"],
            "pred_volume_cm3": pr_l[p]["volume_cm3"],
            "group": "small" if gt_l[g]["volume_cm3"] < small_threshold_cm3 else "large",
            "centroid_dist_mm": dist,
            "dice": ov["dice"],
            "precision": ov["precision"],
            "recall": ov["recall"],
            "hd95_mm": surf["hd95"],
        })
    return {
        "n_gt_lesions": len(gt_l),
        "n_pred_lesions": len(pr_l),
        "n_matched": len(matched),
        "lesion_recall": len(matched) / len(gt_l) if gt_l else float("nan"),
        "lesion_precision": len(matched) / len(pr_l) if pr_l else float("nan"),
        "n_gt_small": sum(1 for x in gt_l if x["volume_cm3"] < small_threshold_cm3),
        "n_gt_large": sum(1 for x in gt_l if x["volume_cm3"] >= small_threshold_cm3),
        "n_matched_small": sum(1 for pl in per_lesion if pl["group"] == "small"),
        "n_matched_large": sum(1 for pl in per_lesion if pl["group"] == "large"),
        "per_lesion": per_lesion,
    }


def aggregate_lesion_metrics(case_results: list[dict]) -> dict:
    gt_total = sum(x["n_gt_lesions"] for x in case_results)
    pr_total = sum(x["n_pred_lesions"] for x in case_results)
    matched = sum(x["n_matched"] for x in case_results)
    gt_small = sum(x["n_gt_small"] for x in case_results)
    gt_large = sum(x["n_gt_large"] for x in case_results)
    m_small = sum(x["n_matched_small"] for x in case_results)
    m_large = sum(x["n_matched_large"] for x in case_results)
    all_lesions = [pl for x in case_results for pl in x["per_lesion"]]

    def _stat(vals):
        v = np.array([z for z in vals if not np.isnan(z)], dtype=np.float64)
        return {"mean": float(v.mean()) if len(v) else float("nan"),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "n": int(len(v))}

    out = {
        "n_gt_lesions": gt_total, "n_pred_lesions": pr_total, "n_matched": matched,
        "lesion_recall": matched / gt_total if gt_total else float("nan"),
        "lesion_precision": matched / pr_total if pr_total else float("nan"),
        "small_lesion_recall": m_small / gt_small if gt_small else float("nan"),
        "large_lesion_recall": m_large / gt_large if gt_large else float("nan"),
        "n_gt_small": gt_small, "n_gt_large": gt_large,
        "case_detection_rate": float(np.mean([x["n_matched"] > 0 for x in case_results if x["n_gt_lesions"] > 0])),
    }
    for grp in ("small", "large", "all"):
        sub = [pl for pl in all_lesions if grp == "all" or pl["group"] == grp]
        out[f"lesion_{grp}"] = {
            "n": len(sub),
            "dice": _stat([pl["dice"] for pl in sub]),
            "precision": _stat([pl["precision"] for pl in sub]),
            "recall": _stat([pl["recall"] for pl in sub]),
            "hd95_mm": _stat([pl["hd95_mm"] for pl in sub]),
        }
    return out
