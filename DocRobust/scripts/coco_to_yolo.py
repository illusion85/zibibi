"""
coco_to_yolo.py — DocRobust: 把 COCO JSON 转成 ultralytics YOLO 分割格式。

P0-1 修复要点：
  - 归一化坐标严格裁剪到 [0, 1]，消除 ultralytics "non-normalized or out of bounds" 警告
  - 校验多边形有效性（顶点数/面积/自交），异常回退 bbox 矩形并记录日志，不静默丢弃
  - 支持独立输入/输出目录，保存转换日志与统计报告

YOLO 分割格式：
  - images/{train,val}/*.png、labels/{train,val}/*.txt
  - 每行：class_id x1 y1 x2 y2 ...（归一化多边形顶点）
  - COCO 1-based（1..11）→ YOLO 0-based（0..10）

用法：
  python scripts/coco_to_yolo.py --coco-dir outputs/data_v2/coco --out-dir outputs/data_v2/yolo
"""
import argparse
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = [
    "Caption", "Footnote", "Formula", "List-item", "Page-footer",
    "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
]


def _poly_area(pts):
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, c):
    return (min(a[0], b[0]) - 1e-9 <= c[0] <= max(a[0], b[0]) + 1e-9
            and min(a[1], b[1]) - 1e-9 <= c[1] <= max(a[1], b[1]) + 1e-9)


def _segments_intersect(p1, q1, p2, q2):
    o1, o2 = _orient(p1, q1, p2), _orient(p1, q1, q2)
    o3, o4 = _orient(p2, q2, p1), _orient(p2, q2, q1)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    for o, a, b, c in [(o1, p1, q1, p2), (o2, p1, q1, q2),
                       (o3, p2, q2, p1), (o4, p2, q2, q1)]:
        if abs(o) <= 1e-12 and _on_segment(a, b, c):
            return True
    return False


def _is_simple(pts):
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if (j + 1) % n == i or (i + 1) % n == j:
                continue
            if _segments_intersect(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return False
    return True


def _normalize_polygon(poly, w, h, stats, anomalies, ctx):
    """绝对坐标多边形 → 归一化 [0,1] 顶点列表，越界裁剪并校验有效性。"""
    if poly is None or len(poly) < 6 or len(poly) % 2 != 0:
        stats["poly_invalid"] += 1
        anomalies.append({**ctx, "reason": "invalid_coord_count"})
        return None
    pts = []
    n_clip = 0
    for i in range(0, len(poly), 2):
        x, y = float(poly[i]), float(poly[i + 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            stats["poly_invalid"] += 1
            anomalies.append({**ctx, "reason": "non_finite"})
            return None
        nx = min(max(x / w, 0.0), 1.0)
        ny = min(max(y / h, 0.0), 1.0)
        if nx != x / w or ny != y / h:
            n_clip += 1
        pts.append((nx, ny))
    if n_clip:
        stats["polys_clipped"] += 1
        stats["vertices_clipped"] += n_clip
    # 去重连续重复点
    dedup = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - dedup[-1][0]) > 1e-9 or abs(p[1] - dedup[-1][1]) > 1e-9:
            dedup.append(p)
    if len(dedup) > 1 and abs(dedup[0][0] - dedup[-1][0]) <= 1e-9 and abs(dedup[0][1] - dedup[-1][1]) <= 1e-9:
        dedup.pop()
    if len(dedup) < 3:
        stats["poly_invalid"] += 1
        anomalies.append({**ctx, "reason": "degenerate_after_clip"})
        return None
    if _poly_area(dedup) <= 1e-10:
        stats["poly_invalid"] += 1
        anomalies.append({**ctx, "reason": "zero_area"})
        return None
    if not _is_simple(dedup):
        stats["poly_invalid"] += 1
        anomalies.append({**ctx, "reason": "self_intersecting"})
        return None
    return dedup


def convert_split(split, coco_dir, yolo_dir, stats, anomalies):
    coco = json.loads((coco_dir / f"{split}.json").read_text("utf-8"))
    cat_map = {c["id"]: i for i, c in enumerate(coco["categories"])}
    img_info = {img["id"]: img for img in coco["images"]}
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    img_out = yolo_dir / "images" / split
    lbl_out = yolo_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_instances = 0
    n_skipped = 0
    for img_id, info in img_info.items():
        src_png = coco_dir / "images" / info["file_name"]
        dst_png = img_out / info["file_name"]
        if not src_png.exists():
            raise FileNotFoundError(f"COCO 图像缺失: {src_png}")
        if not dst_png.exists():
            try:
                os.link(src_png, dst_png)
            except OSError:
                shutil.copy2(src_png, dst_png)

        w, h = info["width"], info["height"]
        anns = anns_by_img.get(img_id, [])
        lines = []
        for ann in anns:
            cid = ann["category_id"]
            if cid not in cat_map:
                n_skipped += 1
                continue
            ctx = {"split": split, "image_id": img_id, "file_name": info["file_name"],
                   "category_id": cid, "ann_id": ann["id"]}
            yolo_cls = cat_map[cid]
            seg = ann.get("segmentation")
            pts = None
            if seg:
                pts = _normalize_polygon(seg[0], w, h, stats, anomalies, ctx)
            if pts is None:
                # 回退用裁剪后的 bbox 构造矩形多边形
                x, y, bw, bh = ann["bbox"]
                x1, y1 = min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)
                x2, y2 = min(max((x + bw) / w, 0.0), 1.0), min(max((y + bh) / h, 0.0), 1.0)
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                stats["poly_fallback_bbox"] += 1
                anomalies.append({**ctx, "reason": "fallback_to_bbox"})
            coords = " ".join(f"{v:.6f}" for p in pts for v in p)
            lines.append(f"{yolo_cls} {coords}")
            n_instances += 1

        txt_path = lbl_out / f"{info['file_name'].rsplit('.', 1)[0]}.txt"
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), "utf-8")

    # 图像与标签一一对应校验
    img_files = {p.stem for p in img_out.glob("*.png")}
    lbl_files = {p.stem for p in lbl_out.glob("*.txt")}
    missing_labels = sorted(img_files - lbl_files)
    missing_images = sorted(lbl_files - img_files)
    stats[f"{split}_images"] = len(img_info)
    stats[f"{split}_instances"] = n_instances
    stats[f"{split}_skipped"] = n_skipped
    stats[f"{split}_missing_labels"] = len(missing_labels)
    stats[f"{split}_missing_images"] = len(missing_images)
    return {"split": split, "images": len(img_info), "instances": n_instances,
            "skipped": n_skipped, "missing_labels": len(missing_labels),
            "missing_images": len(missing_images)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-dir", default=str(ROOT / "outputs" / "data_v2" / "coco"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "data_v2" / "yolo"))
    args = ap.parse_args()

    coco_dir = Path(args.coco_dir)
    yolo_dir = Path(args.out_dir)
    if not coco_dir.is_absolute():
        coco_dir = ROOT / coco_dir
    if not yolo_dir.is_absolute():
        yolo_dir = ROOT / yolo_dir
    log_dir = yolo_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_dir / "coco_to_yolo.log", "w", encoding="utf-8"),
                  logging.StreamHandler()],
    )
    logger = logging.getLogger("coco_to_yolo")

    stats = {"poly_invalid": 0, "polys_clipped": 0, "vertices_clipped": 0,
             "poly_fallback_bbox": 0}
    anomalies = []
    results = []
    for split in ["train", "val"]:
        r = convert_split(split, coco_dir, yolo_dir, stats, anomalies)
        results.append(r)
        logger.info("[%s] images=%d instances=%d skipped=%d missing_labels=%d missing_images=%d",
                    split, r["images"], r["instances"], r["skipped"],
                    r["missing_labels"], r["missing_images"])

    data_yaml = {
        "path": str(yolo_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(NAMES)},
    }
    (yolo_dir / "data.yaml").write_text(
        yaml.dump(data_yaml, sort_keys=False, allow_unicode=True), "utf-8"
    )
    anomaly_path = log_dir / "yolo_anomalies.jsonl"
    with open(anomaly_path, "w", encoding="utf-8") as f:
        for a in anomalies:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    stats["splits"] = results
    stats["n_anomaly_records"] = len(anomalies)
    stats["anomaly_log"] = str(anomaly_path)
    stats["captured_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report_path = yolo_dir.parent / "yolo_conversion_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("data.yaml -> %s", yolo_dir / "data.yaml")
    logger.info("转换报告 -> %s", report_path)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
