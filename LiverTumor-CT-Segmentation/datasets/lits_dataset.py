"""PyTorch datasets for LiTS 2D slices and 3D case-level inference."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from .augmentation import augment_slice, perturb_slice
from .preprocessing import hu_clip_normalize


def tumor_boundary_from_label(mask: np.ndarray, class_id: int = 2) -> np.ndarray:
    """Binary morphological boundary of a label class (inner + outer 1-pixel band).

    This is an explicit morphological boundary map, NOT a signed distance map.
    """
    fg = mask == class_id
    if not fg.any():
        return np.zeros_like(mask, dtype=np.float32)
    eroded = ndimage.binary_erosion(fg)
    boundary = fg & (~eroded)
    return boundary.astype(np.float32)


class LiTSSliceDataset(Dataset):
    """2D slice dataset built from preprocessed per-case .npz files."""

    def __init__(self, case_ids: list[str], processed_dir: str | Path, cfg: dict,
                 split: str = "train", perturbation: str = "original", seed: int = 0):
        self.case_ids = list(case_ids)
        self.processed_dir = Path(processed_dir)
        self.cfg = cfg
        self.split = split
        self.perturbation = perturbation
        self.seed = seed
        self.index_pool: list[dict] = []
        self._cache: dict[str, dict] = {}
        for cid in self.case_ids:
            imgs = np.load(self.processed_dir / f"{cid}_images.npy", mmap_mode="r", allow_pickle=False)
            labs = np.load(self.processed_dir / f"{cid}_labels.npy", mmap_mode="r", allow_pickle=False)
            self._cache[cid] = {"images": imgs, "labels": labs}
            tumor_slices = np.array([(labs[z] == 2).any() for z in range(labs.shape[0])], dtype=bool)
            for z, has_t in enumerate(tumor_slices.tolist()):
                self.index_pool.append({
                    "case_id": cid,
                    "slice_idx": z,
                    "has_tumor": bool(has_t),
                })
        self.norm_mode = cfg["data"]["norm_mode"]
        self.hu_clip = tuple(cfg["data"]["hu_clip"])
        # Deterministic RNG per sample for reproducible augmentation
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.index_pool)

    def _get_raw(self, idx: int):
        entry = self.index_pool[idx]
        cid, z = entry["case_id"], entry["slice_idx"]
        d = self._cache[cid]
        img = hu_clip_normalize(d["images"][z], self.hu_clip, self.norm_mode)
        mask = d["labels"][z].astype(np.int64)
        boundary = tumor_boundary_from_label(mask, 2)
        return img, mask, boundary, cid, z

    def __getitem__(self, idx: int):
        img, mask, boundary, cid, z = self._get_raw(idx)
        if self.split == "train":
            rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx)
            img, mask, boundary = augment_slice(img, mask, boundary, rng, self.cfg["data"])
        elif self.perturbation != "original":
            rng = np.random.default_rng(self.seed + 7919)
            img = perturb_slice(img, self.perturbation, self.cfg, rng)
        return {
            "image": torch.from_numpy(img[None, ...].astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "boundary": torch.from_numpy(boundary.astype(np.float32)),
            "case_id": cid,
            "slice_idx": z,
        }


class LiTSCaseVolumeDataset(Dataset):
    """Returns a full preprocessed 3D case for case-level inference/3D metrics."""

    def __init__(self, case_ids: list[str], processed_dir: str | Path, cfg: dict, perturbation: str = "original"):
        self.case_ids = list(case_ids)
        self.processed_dir = Path(processed_dir)
        self.cfg = cfg
        self.perturbation = perturbation
        self.norm_mode = cfg["data"]["norm_mode"]
        self.hu_clip = tuple(cfg["data"]["hu_clip"])

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, idx: int):
        cid = self.case_ids[idx]
        imgs = np.load(self.processed_dir / f"{cid}_images.npy", mmap_mode="r", allow_pickle=False)
        labs = np.load(self.processed_dir / f"{cid}_labels.npy", mmap_mode="r", allow_pickle=False)
        meta = json.loads((self.processed_dir / f"{cid}.json").read_text(encoding="utf-8"))
        lo, hi = self.hu_clip
        imgs = np.clip(imgs.astype(np.float32), lo, hi)
        if self.norm_mode == "minmax":
            imgs = (imgs - lo) / max(hi - lo, 1e-6)
        else:
            imgs = (imgs - imgs.mean()) / max(imgs.std(), 1e-6)
        if self.perturbation != "original":
            rng = np.random.default_rng(12345)
            for z in range(imgs.shape[0]):
                imgs[z] = perturb_slice(imgs[z], self.perturbation, self.cfg, rng)
        return {
            "case_id": cid,
            "image": torch.from_numpy(imgs[None, ...].astype(np.float32)),  # (1, Z, H, W)
            "mask": torch.from_numpy(np.asarray(labs).astype(np.int64)),
            "meta": meta,
        }


def save_prediction_nifti(case_id: str, pred_volume: np.ndarray, meta: dict,
                          raw_dir: str | Path, out_path: str | Path) -> None:
    """Restore a ROI-space segmentation back to the original CT grid and save NIfTI."""
    raw_dir = Path(raw_dir)
    src = None
    for sub in ("imagesTr", "imagesTs"):
        p = raw_dir / sub / f"{case_id}.nii.gz"
        if p.exists():
            src = p
            break
    if src is None:
        raise FileNotFoundError(f"Original image for {case_id} not found under {raw_dir}")
    img = nib.load(str(src))
    arr = np.asarray(img.dataobj)
    if list(arr.shape) != meta["shape_orig"]:
        img = nib.as_closest_canonical(img)
        arr = np.asarray(img.dataobj)
    out = np.zeros(arr.shape, dtype=np.uint8)
    x0, x1, y0, y1, z0, z1 = meta["roi_box"]
    H, W = meta["image_size"]
    # pred_volume is (Zroi, H, W) in ROI-resized grid; map back to ROI box resolution
    from datasets.preprocessing import resize_slice
    for i, z in enumerate(range(z0, z1)):
        sl = resize_slice(pred_volume[i].astype(np.uint8), (y1 - y0, x1 - x0), is_label=True)
        out[x0:x1, y0:y1, z] = sl
    nib.save(nib.Nifti1Image(out, img.affine, header=img.header), str(out_path))
