"""3D lesion reconstruction interface for surgical navigation (volume stats + STL mesh)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from skimage import measure

from config import ROOT, save_json
from metrics.lesion_metrics import connected_lesions


def write_ascii_stl(verts: np.ndarray, faces: np.ndarray, path: Path) -> None:
    with path.open("w", encoding="ascii") as f:
        f.write("solid liver_tumor\n")
        for tri in faces:
            a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            n = np.cross(b - a, c - a)
            norm = np.linalg.norm(n)
            n = n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            f.write(f"  facet normal {n[0]:.5e} {n[1]:.5e} {n[2]:.5e}\n    outer loop\n")
            for p in (a, b, c):
                f.write(f"      vertex {p[0]:.5e} {p[1]:.5e} {p[2]:.5e}\n")
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid liver_tumor\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="NPZ with key 'pred' (Z,H,W) or NIfTI mask")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--out", default="results/reconstruction")
    ap.add_argument("--export-stl", action="store_true")
    args = ap.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.pred.endswith(".npz"):
        pred = np.load(args.pred, allow_pickle=False)["pred"]
        meta = json.loads((ROOT / "data" / "processed" / f"{args.case_id}.json").read_text(encoding="utf-8"))
        spacing = meta["spacing_crop"]  # (x, y, z) mm
    else:
        import nibabel as nib
        img = nib.load(args.pred)
        pred = np.asarray(img.dataobj)
        spacing = tuple(img.header.get_zooms()[:3])
        meta = {}
    tumor = pred == 2
    lesions = connected_lesions(tumor, spacing)
    report = {
        "case_id": args.case_id,
        "spacing_mm_xyz": list(spacing),
        "n_tumor_lesions": len(lesions),
        "tumor_volume_cm3": sum(x["volume_cm3"] for x in lesions),
        "liver_volume_cm3": float((pred == 1).sum() * np.prod(spacing) / 1000.0),
        "lesions": [{k: v for k, v in x.items() if k != "coords"} for x in lesions],
    }
    save_json(report, out_dir / f"{args.case_id}_reconstruction.json")
    if args.export_stl and lesions:
        # Marching cubes in voxel space (z, y, x) -> physical mm coordinates (x, y, z)
        verts, faces, _, _ = measure.marching_cubes(tumor.astype(np.float32), level=0.5, spacing=(1, 1, 1))
        phys = np.stack([verts[:, 2] * spacing[0], verts[:, 1] * spacing[1], verts[:, 0] * spacing[2]], axis=1)
        write_ascii_stl(phys, faces, out_dir / f"{args.case_id}_tumor.stl")
    print(f"{args.case_id}: {len(lesions)} lesions, tumor volume={report['tumor_volume_cm3']:.3f} cm3, "
          f"liver volume={report['liver_volume_cm3']:.1f} cm3")


if __name__ == "__main__":
    main()
