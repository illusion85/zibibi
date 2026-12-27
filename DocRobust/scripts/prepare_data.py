"""
prepare_data.py — DocRobust: 把 DocLayNet v1.2 parquet 转 COCO 格式 + 导出 PNG。

关键约束（总控 P0-1）：
  - 保留原始数据，使用独立输出目录（默认 outputs/data_v2/coco）
  - 坐标裁剪至 [0, width] / [0, height]，保证归一化后严格落在 [0, 1]
  - 校验多边形有效性（顶点数、非退化面积、非自交），异常不静默删除：回退 bbox 或记录清单
  - 文档级划分 + 跨 split 泄漏检查（seed=42）
  - 保存转换日志与最终数据统计报告
  - 修复旧版 PNG 导出与 COCO image_id 错配的问题

DocLayNet v1.2 真实 schema（已对 parquet 核实）：
  - image.bytes 内嵌 PNG 二进制（image.path=None）
  - bboxes 为 xywh
  - category_id 为 1-based，共 11 类（1..11，0 为占位）
  - segmentation 为 object 数组，每元素是一个 (2*k,) float 多边形坐标

用法：
  python scripts/prepare_data.py --dataset doclaynet --train-shards 21 --seed 42
"""
import argparse
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

# DocLayNet v1.2 官方类别（1-based，共 11 类；0 为占位不使用）
DOCLAYNET_CATEGORIES = [
    {"id": 1, "name": "Caption"},
    {"id": 2, "name": "Footnote"},
    {"id": 3, "name": "Formula"},
    {"id": 4, "name": "List-item"},
    {"id": 5, "name": "Page-footer"},
    {"id": 6, "name": "Page-header"},
    {"id": 7, "name": "Picture"},
    {"id": 8, "name": "Section-header"},
    {"id": 9, "name": "Table"},
    {"id": 10, "name": "Text"},
    {"id": 11, "name": "Title"},
]
CATEGORY_BY_ID = {c["id"]: c for c in DOCLAYNET_CATEGORIES}


def _seg_to_list(seg):
    """把 parquet 里的 segmentation 多边形转成 COCO 的 list-of-list-of-float。"""
    polys = []
    stack = [seg]
    while stack:
        cur = stack.pop()
        if isinstance(cur, np.ndarray):
            if cur.dtype == object:
                stack.extend(list(cur))
                continue
            polys.append(cur.astype(float).reshape(-1).tolist())
        elif isinstance(cur, (list, tuple)):
            stack.extend(list(cur))
        else:
            continue
    return polys if polys else []


def _poly_area(pts):
    """多边形面积（Shoelace），pts 为 [(x,y), ...]。"""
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
    return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))


def _segments_intersect(p1, q1, p2, q2):
    """判断线段 p1q1 与 p2q2 是否相交（含共线重叠与端点接触）。"""
    o1, o2 = _orient(p1, q1, p2), _orient(p1, q1, q2)
    o3, o4 = _orient(p2, q2, p1), _orient(p2, q2, q1)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if o1 == 0 and _on_segment(p1, q1, p2):
        return True
    if o2 == 0 and _on_segment(p1, q1, q2):
        return True
    if o3 == 0 and _on_segment(p2, q2, p1):
        return True
    if o4 == 0 and _on_segment(p2, q2, q1):
        return True
    return False


def _is_simple_polygon(pts):
    """检查多边形是否自交（相邻边共享端点属正常，跳过）。"""
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                return False
    return True


def _clean_polygon(flat, w, h):
    """把绝对坐标多边形裁剪到 [0,w]x[0,h]，返回 (poly_list, n_clipped, reason)。"""
    if flat is None or len(flat) < 6 or len(flat) % 2 != 0:
        return None, 0, "invalid_coord_count"
    pts = []
    n_clipped = 0
    for i in range(0, len(flat), 2):
        x, y = float(flat[i]), float(flat[i + 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None, n_clipped, "non_finite"
        xc, yc = min(max(x, 0.0), float(w)), min(max(y, 0.0), float(h))
        if xc != x or yc != y:
            n_clipped += 1
        pts.append((xc, yc))
    # 去除连续重复点
    dedup = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - dedup[-1][0]) > 1e-9 or abs(p[1] - dedup[-1][1]) > 1e-9:
            dedup.append(p)
    if len(dedup) > 1 and abs(dedup[0][0] - dedup[-1][0]) <= 1e-9 and abs(dedup[0][1] - dedup[-1][1]) <= 1e-9:
        dedup.pop()
    if len(dedup) < 3:
        return None, n_clipped, "degenerate_after_clip"
    area = _poly_area(dedup)
    if area <= 1e-4:
        return None, n_clipped, "zero_area"
    if not _is_simple_polygon(dedup):
        return None, n_clipped, "self_intersecting"
    out = [v for p in dedup for v in (round(p[0], 4), round(p[1], 4))]
    return out, n_clipped, None


def parse_page(row, stats=None, anomalies=None):
    """从 parquet 一行解析出一页，返回 dict 或 None。"""
    meta = row["metadata"]
    w = int(meta["coco_width"])
    h = int(meta["coco_height"])
    doc_id = meta.get("original_filename") or meta.get("page_hash") or "unknown_doc"
    page_hash = meta.get("page_hash") or ""

    image_bytes = row["image"]["bytes"]
    if image_bytes is None:
        if stats is not None:
            stats["pages_missing_image"] += 1
        return None

    bboxes = row["bboxes"]
    cats = row["category_id"]
    segs = row.get("segmentation", [None] * len(bboxes))
    areas = row.get("area", [None] * len(bboxes))

    anns = []
    for i, bbox in enumerate(bboxes):
        x, y, bw, bh = (float(v) for v in bbox)
        cid = int(cats[i])
        if cid not in CATEGORY_BY_ID:
            if stats is not None:
                stats["dropped_unknown_category"] += 1
            continue

        # bbox 裁剪
        x1, y1 = min(max(x, 0.0), float(w)), min(max(y, 0.0), float(h))
        x2, y2 = min(max(x + bw, 0.0), float(w)), min(max(y + bh, 0.0), float(h))
        if x2 - x1 <= 1e-4 or y2 - y1 <= 1e-4:
            if stats is not None:
                stats["dropped_invalid_bbox"] += 1
            if anomalies is not None:
                anomalies.append({"type": "dropped_invalid_bbox", "doc_id": doc_id,
                                  "page_hash": page_hash, "category_id": cid, "bbox": [x, y, bw, bh]})
            continue
        if x1 != x or y1 != y or x2 != x + bw or y2 != y + bh:
            if stats is not None:
                stats["bbox_clipped"] += 1

        ann = {
            "bbox": [round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)],
            "category_id": cid,
            "area": round((x2 - x1) * (y2 - y1), 4),
            "iscrowd": 0,
        }

        # segmentation 裁剪与校验
        poly_list = []
        if segs[i] is not None:
            raw_polys = _seg_to_list(segs[i])
            for rp in raw_polys:
                cleaned, n_clip, reason = _clean_polygon(rp, w, h)
                if stats is not None:
                    stats["polygon_vertices_clipped"] += n_clip
                if cleaned is None:
                    if stats is not None:
                        stats["polygon_invalid"] += 1
                    if anomalies is not None:
                        anomalies.append({"type": "polygon_invalid", "reason": reason,
                                          "doc_id": doc_id, "page_hash": page_hash,
                                          "category_id": cid, "raw_poly": rp[:12]})
                    continue
                if n_clip > 0:
                    if stats is not None:
                        stats["polygon_clipped"] += 1
                poly_list.append(cleaned)

        if poly_list:
            ann["segmentation"] = poly_list
        else:
            # 回退用裁剪后的 bbox 构造矩形，不静默丢弃标注
            if stats is not None:
                stats["polygon_fallback_bbox"] += 1
            if anomalies is not None:
                anomalies.append({"type": "polygon_fallback_bbox", "doc_id": doc_id,
                                  "page_hash": page_hash, "category_id": cid})
            ann["segmentation"] = [[x1, y1, x2, y1, x2, y2, x1, y2]]

        anns.append(ann)

    return {
        "width": w,
        "height": h,
        "doc_id": doc_id,
        "page_hash": page_hash,
        "png_bytes": image_bytes,
        "annotations": anns,
    }


def build_coco(shard_files, seed=42, doc_level_split=True, val_ratio=0.2, stats=None, anomalies=None):
    """读多个分片，组装 COCO dict + 保留页面元数据，做文档级划分。"""
    if stats is None:
        stats = Counter()
    if anomalies is None:
        anomalies = []

    pages = []
    cat_counter = Counter()

    for sf in shard_files:
        parquet = pq.ParquetFile(str(sf))
        stats["shards_read"] += 1
        for rg in range(parquet.num_row_groups):
            tbl = parquet.read_row_group(rg).to_pandas()
            for _, row in tbl.iterrows():
                stats["rows_read"] += 1
                page = parse_page(row, stats=stats, anomalies=anomalies)
                if page is None:
                    stats["pages_skipped"] += 1
                    continue
                if not page["annotations"]:
                    stats["empty_pages"] += 1
                    continue
                pages.append(page)
                for a in page["annotations"]:
                    cat_counter[a["category_id"]] += 1

    # 文档级划分：同一文档的所有页只能在同一 split
    rng = np.random.RandomState(seed)
    unique_docs = list(dict.fromkeys(p["doc_id"] for p in pages))
    rng.shuffle(unique_docs)
    n_val_docs = max(1, int(len(unique_docs) * val_ratio))
    val_docs = set(unique_docs[:n_val_docs]) if doc_level_split else set()
    if not doc_level_split:
        rng.shuffle(pages)
        n_val = int(len(pages) * val_ratio)
        val_pages = set(id(p) for p in pages[:n_val])

    train_coco = _empty_coco(DOCLAYNET_CATEGORIES)
    val_coco = _empty_coco(DOCLAYNET_CATEGORIES)
    img_id = 0
    ann_id = 0
    # 关键修复：显式记录每个 COCO image 对应的 page，避免 zip 顺序错配
    export_map = []  # (split, file_name, png_bytes, width, height)

    for page in pages:
        is_val = (page["doc_id"] in val_docs) if doc_level_split else (id(page) in val_pages)
        split = "val" if is_val else "train"
        file_name = f"{img_id}.png"
        img_entry = {
            "id": img_id,
            "file_name": file_name,
            "width": page["width"],
            "height": page["height"],
            "doc_id": page["doc_id"],
            "page_hash": page["page_hash"],
        }
        (val_coco if is_val else train_coco)["images"].append(img_entry)
        for a in page["annotations"]:
            a = dict(a)
            a["id"] = ann_id
            a["image_id"] = img_id
            (val_coco if is_val else train_coco)["annotations"].append(a)
            ann_id += 1
        export_map.append((split, file_name, page["png_bytes"], page["width"], page["height"]))
        img_id += 1

    # 文档级划分泄漏检查
    train_docs = set(im["doc_id"] for im in train_coco["images"])
    val_docs_used = set(im["doc_id"] for im in val_coco["images"])
    leaked_docs = sorted(train_docs & val_docs_used)

    stats = dict(stats)
    stats.update({
        "n_pages": len(pages),
        "n_train": len(train_coco["images"]),
        "n_val": len(val_coco["images"]),
        "n_train_anns": len(train_coco["annotations"]),
        "n_val_anns": len(val_coco["annotations"]),
        "n_unique_docs": len(unique_docs),
        "n_train_docs": len(train_docs),
        "n_val_docs": len(val_docs_used),
        "doc_split_leak_docs": len(leaked_docs),
        "doc_split_leak_examples": leaked_docs[:10],
        "category_distribution": {CATEGORY_BY_ID[c]["name"]: cat_counter.get(c, 0)
                                  for c in sorted(CATEGORY_BY_ID)},
        "category_id_distribution": {str(c): cat_counter.get(c, 0) for c in sorted(CATEGORY_BY_ID)},
        "doc_level_split": doc_level_split,
        "seed": seed,
        "val_ratio": val_ratio,
    })
    return train_coco, val_coco, export_map, stats, anomalies


def _empty_coco(categories):
    return {"info": {"description": "DocRobust DocLayNet v1.2", "version": "v2"},
            "categories": categories, "images": [], "annotations": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="doclaynet")
    ap.add_argument("--train-shards", type=int, default=21,
                    help="读取前 N 个 train 分片（每个约 964 页）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "data_v2" / "coco"),
                    help="独立输出目录，保留原始数据与旧产物")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    img_dir = out_dir / "images"
    log_dir = out_dir.parent / "logs"
    img_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / "prepare_data.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, "w", encoding="utf-8"),
                  logging.StreamHandler()],
    )
    logger = logging.getLogger("prepare_data")

    raw_dir = ROOT / "data" / "raw" / "doclaynet_v1.2"
    shard_files = sorted(raw_dir.glob("train-*.parquet"))[: args.train_shards]
    valid_shards = []
    for sf in shard_files:
        try:
            pq.ParquetFile(str(sf)).metadata
            valid_shards.append(sf)
        except Exception as e:
            logger.warning("跳过损坏/未完成分片 %s: %s", sf.name, e)
    if not valid_shards:
        raise RuntimeError(f"未找到可用分片于 {raw_dir}，请先下载数据")
    logger.info("有效分片 %d 个: %s", len(valid_shards),
                ", ".join(s.name for s in valid_shards))

    t0 = time.time()
    stats_counter = Counter()
    anomalies = []
    train_coco, val_coco, export_map, stats, anomalies = build_coco(
        valid_shards, seed=args.seed, val_ratio=args.val_ratio,
        stats=stats_counter, anomalies=anomalies,
    )
    logger.info("解析完成: %d 页, 耗时 %.1fs", stats["n_pages"], time.time() - t0)

    # 按显式 export_map 导出 PNG（修复旧版 zip 顺序错配）
    n_written = 0
    for split, file_name, png_bytes, w, h in export_map:
        fp = img_dir / file_name
        if not fp.exists():
            fp.write_bytes(png_bytes)
            n_written += 1

    for split, coco in [("train", train_coco), ("val", val_coco)]:
        with open(out_dir / f"{split}.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
    logger.info("导出 PNG %d 张, COCO train/val JSON 已写入 %s", n_written, out_dir)

    # 异常样本清单（不静默删除）
    anomaly_path = out_dir.parent / "logs" / "anomalies.jsonl"
    with open(anomaly_path, "w", encoding="utf-8") as f:
        for a in anomalies:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    stats["seconds"] = round(time.time() - t0, 1)
    stats["n_images_exported"] = n_written
    stats["n_anomaly_records"] = len(anomalies)
    stats["shard_names"] = [s.name for s in valid_shards]
    stats["captured_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stats["output_dir"] = str(out_dir)
    stats["anomaly_log"] = str(anomaly_path)

    report_path = out_dir.parent / "data_validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info("统计报告 -> %s", report_path)
    logger.info("文档级划分泄漏文档数: %d", stats["doc_split_leak_docs"])
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
