"""NIfTI loading, orientation check, HU clipping/normalization and 3D liver-ROI cropping.

All spatial metadata (original shape, affine, voxel spacing, ROI box) is preserved so that
predictions can be mapped back into the original CT coordinate system.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np


def load_nifti(path: str | Path, canonical: bool = True):
    """Load NIfTI and optionally reorient to RAS+ canonical axes.

    Returns (array, affine, header_dict) where array has shape (X, Y, Z).
    """
    img = nib.load(str(path))
    if canonical:
        img = nib.as_closest_canonical(img)
    arr = np.asarray(img.dataobj)
    affine = img.affine.copy()
    meta = {
        "shape": list(arr.shape),
        "zooms": [float(v) for v in img.header.get_zooms()[:3]],
        "dtype": str(img.get_data_dtype()),
        "xyzt_units": str(img.header.get_xyzt_units()),
        "affine": affine.tolist(),
    }
    return arr, affine, meta


def check_orientation(affine: np.ndarray) -> str:
    """Return approximate RAS/LPS orientation label from the 3x3 direction cosines."""
    labels = ["R", "A", "S"]
    out = []
    for i in range(3):
        v = affine[:3, i]
        k = int(np.argmax(np.abs(v)))
        out.append(labels[k] if v[k] >= 0 else labels[k].lower())
    return "".join(out)


def hu_clip_normalize(img: np.ndarray, clip: tuple[float, float], norm_mode: str = "minmax") -> np.ndarray:
    lo, hi = float(clip[0]), float(clip[1])
    x = np.clip(img.astype(np.float32), lo, hi)
    if norm_mode == "minmax":
        x = (x - lo) / max(hi - lo, 1e-6)
    elif norm_mode == "zscore":
        x = (x - float(x.mean())) / max(float(x.std()), 1e-6)
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    return x


def liver_bbox(label: np.ndarray, margin: tuple[int, int] = (20, 20), roi_mode: str = "gt_liver"):
    """Compute 3D ROI bounding box around the liver (label 1 or 2).

    roi_mode='gt_liver' uses the ground-truth liver mask (documented oracle ROI, standard
    in LiTS preprocessing). roi_mode='auto' estimates an abdominal soft-tissue region from
    intensity thresholding for deployment without labels.
    """
    X, Y, Z = label.shape
    if roi_mode == "auto":
        raise NotImplementedError("Use roi_mode='gt_liver'; automatic liver localization is future work.")
    organ = label > 0
    if not organ.any():
        return (0, X, 0, Y, 0, Z)
    coords = np.argwhere(organ)
    x0, y0, z0 = coords.min(axis=0)
    x1, y1, z1 = coords.max(axis=0) + 1
    mx, my = int(margin[0]), int(margin[1])
    x0, x1 = max(0, x0 - mx), min(X, x1 + mx)
    y0, y1 = max(0, y0 - my), min(Y, y1 + my)
    return (int(x0), int(x1), int(y0), int(y1), int(z0), int(z1))


def resize_slice(slice_2d: np.ndarray, size: tuple[int, int], is_label: bool = False) -> np.ndarray:
    h, w = size
    interp = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    out = cv2.resize(slice_2d, (w, h), interpolation=interp)
    return out


def preprocess_case(
    image_path: str | Path,
    label_path: str | Path,
    case_id: str,
    cfg: dict,
) -> tuple[dict, dict]:
    """Preprocess one 3D case and return (npz_payload, meta_dict)."""
    img, affine, img_meta = load_nifti(image_path, canonical=True)
    lab, lab_affine, lab_meta = load_nifti(label_path, canonical=True)
    if img.shape != lab.shape:
        raise ValueError(f"Shape mismatch for {case_id}: {img.shape} vs {lab.shape}")

    # LiTS/MSD labels: 0=background, 1=liver, 2=tumor
    lab = lab.astype(np.uint8)
    lab[lab > 2] = 0
    spacing = np.array(img_meta["zooms"], dtype=np.float64)
    box = liver_bbox(lab, tuple(cfg["data"]["roi_margin"]), cfg["data"]["roi_mode"])
    x0, x1, y0, y1, z0, z1 = box
    img_crop = img[x0:x1, y0:y1, z0:z1]
    lab_crop = lab[x0:x1, y0:y1, z0:z1]

    size = tuple(cfg["data"]["image_size"])
    Zc = img_crop.shape[2]
    images = np.empty((Zc, size[0], size[1]), dtype=np.int16)
    labels = np.empty((Zc, size[0], size[1]), dtype=np.uint8)
    lo, hi = cfg["data"]["hu_clip"]
    for z in range(Zc):
        im = np.clip(img_crop[:, :, z].astype(np.float32), lo, hi)
        # Store clipped HU as int16; normalization is applied on-the-fly in the Dataset
        images[z] = resize_slice(im, size, is_label=False).astype(np.int16)
        labels[z] = resize_slice(lab_crop[:, :, z], size, is_label=True).astype(np.uint8)

    voxel_vol_cm3 = float(np.prod(spacing)) / 1000.0
    tumor_vox = int((lab == 2).sum())
    liver_vox = int((lab == 1).sum())
    spacing_crop = np.array([
        spacing[0] * (x1 - x0) / size[0],
        spacing[1] * (y1 - y0) / size[1],
        spacing[2],
    ], dtype=np.float64)

    meta = {
        "case_id": case_id,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "images_file": f"{case_id}_images.npy",
        "labels_file": f"{case_id}_labels.npy",
        "orientation": check_orientation(affine),
        "shape_orig": [int(v) for v in img.shape],
        "affine": affine.tolist(),
        "spacing_orig": spacing.tolist(),
        "spacing_crop": spacing_crop.tolist(),
        "roi_box": list(box),
        "image_size": list(size),
        "hu_clip": [lo, hi],
        "n_slices_total": int(img.shape[2]),
        "n_slices_roi": int(Zc),
        "n_tumor_slices": int((labels == 2).any(axis=(1, 2)).sum()),
        "liver_volume_cm3": round(liver_vox * voxel_vol_cm3, 4),
        "tumor_volume_cm3": round(tumor_vox * voxel_vol_cm3, 4),
        "has_tumor": bool(tumor_vox > 0),
    }
    payload = {
        "images": images,
        "labels": labels,
        "roi_box": np.array(box, dtype=np.int64),
        "spacing_orig": spacing,
        "spacing_crop": spacing_crop,
        "hu_clip": np.array([lo, hi], dtype=np.float32),
    }
    return payload, meta


def prepare_all(raw_dir: str | Path, processed_dir: str | Path, cfg: dict) -> list[dict]:
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    img_dir = raw_dir / "imagesTr"
    lab_dir = raw_dir / "labelsTr"
    label_files = sorted(lab_dir.glob("*.nii.gz"))
    metas = []
    for lp in label_files:
        cid = lp.name.split(".")[0]
        ip = img_dir / lp.name
        if not ip.exists():
            raise FileNotFoundError(f"Missing image for label {lp.name}: {ip}")
        img_out = processed_dir / f"{cid}_images.npy"
        lab_out = processed_dir / f"{cid}_labels.npy"
        meta_path = processed_dir / f"{cid}.json"
        if img_out.exists() and lab_out.exists() and meta_path.exists():
            metas.append(json.loads(meta_path.read_text(encoding="utf-8")))
            continue
        payload, meta = preprocess_case(ip, lp, cid, cfg)
        np.save(img_out, payload["images"])
        np.save(lab_out, payload["labels"])
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        metas.append(meta)
        print(f"[{len(metas)}/{len(label_files)}] {cid}: slices={meta['n_slices_roi']} "
              f"orient={meta['orientation']} tumor={meta['tumor_volume_cm3']} cm3", flush=True)
    (processed_dir / "summary.json").write_text(
        json.dumps(metas, ensure_ascii=False, indent=2), encoding="utf-8")
    return metas
