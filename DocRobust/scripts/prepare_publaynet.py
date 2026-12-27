"""prepare_publaynet.py — PubLayNet 跨域测试集转换（第二阶段公开数据集）。

来源：https://huggingface.co/datasets/creative-graphic-design/PubLayNet
许可：CDLA-Permissive-1.0
本脚本只转换已下载的 validation parquet 分片，用于「DocLayNet 训练 → PubLayNet 测试」
的跨数据集泛化评测，不做跨域训练，也不把两类标签直接混淆。

类别映射（PubLayNet 1-based -> 统一 5 类 0-based；并保留与 DocLayNet 的对应关系）：
    PubLayNet 1:text   -> id 0 <-> DocLayNet Text(9)
    PubLayNet 2:title  -> id 1 <-> DocLayNet Title(10)
    PubLayNet 3:list   -> id 2 <-> DocLayNet List-item(3)
    PubLayNet 4:table  -> id 3 <-> DocLayNet Table(8)
    PubLayNet 5:figure -> id 4 <-> DocLayNet Picture(6)

输出：outputs/publaynet/{coco/test.json, images/, yolo/}
"""
import argparse
import io
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "publaynet"
OUT = ROOT / "outputs" / "publaynet"

# PubLayNet 1-based category_id -> (0-based id, name, DocLayNet 0-based id)
CATEGORY_MAP = {
    1: (0, "text", 9),
    2: (1, "title", 10),
    3: (2, "list", 3),
    4: (3, "table", 8),
    5: (4, "figure", 6),
}
DOCLAYNET_TO_PUBLAYNET = {v[2]: v[0] for v in CATEGORY_MAP.values()}


def mask_to_polygons(mask_bytes, bbox, min_area=16.0, epsilon=1.5):
    """把 PNG 二值掩码转成 COCO polygon 列表；失败时回退到 bbox 矩形。"""
    x, y, w, h = [float(v) for v in bbox]
    fallback = [[x, y, x + w, y, x + w, y + h, x, y + h]]
    if not mask_bytes:
        return fallback
    try:
        m = np.asarray(Image.open(io.BytesIO(mask_bytes)).convert("L"))
        m = (m > 127).astype(np.uint8) * 255
    except Exception:
        return fallback
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, epsilon, True).reshape(-1, 2).astype(float)
        if len(c) < 3:
            continue
        pts = []
        for px, py in c:
            pts.extend([round(float(px), 2), round(float(py), 2)])
        polys.append(pts)
    return polys or fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="最多转换页数（None=全部）")
    args = ap.parse_args()

    shards = sorted(RAW.glob("validation-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"未找到 PubLayNet 分片: {RAW}")
    valid = []
    for f in shards:
        try:
            n = pq.ParquetFile(f).metadata.num_rows
            valid.append((f, n))
            print(f"[shard] {f.name}: {n} 页")
        except Exception as e:
            print(f"[skip] {f.name} 不可读: {e}")
    if not valid:
        raise RuntimeError("无可用 PubLayNet 分片")

    img_dir = OUT / "images"
    yolo_img = OUT / "yolo" / "images" / "test"
    yolo_lbl = OUT / "yolo" / "labels" / "test"
    coco_dir = OUT / "coco"
    for d in (img_dir, yolo_img, yolo_lbl, coco_dir):
        d.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": "PubLayNet validation cross-domain test set (DocRobust)"},
        "images": [], "annotations": [],
        "categories": [{"id": i, "name": name, "supercategory": "layout"}
                       for i, name in [(0, "text"), (1, "title"), (2, "list"),
                                       (3, "table"), (4, "figure")]],
    }
    ann_id = 1
    cat_counts = {name: 0 for _, name, _ in CATEGORY_MAP.values()}
    n_pages = 0
    n_skipped = 0

    for f, _ in valid:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg).to_pandas()
            for _, row in df.iterrows():
                if args.limit is not None and n_pages >= args.limit:
                    break
                img_bytes = row["image"]["bytes"]
                try:
                    im = Image.open(io.BytesIO(img_bytes))
                    im.verify()
                except Exception:
                    n_skipped += 1
                    continue
                w, h = int(row["width"]), int(row["height"])
                stem = f"publay_{int(row['image_id']):08d}"
                file_name = f"{stem}.png"
                # 保存 PNG（与 DocLayNet 统一格式）
                (img_dir / file_name).write_bytes(img_bytes)
                try:
                    os.link(img_dir / file_name, yolo_img / file_name)
                except OSError:
                    shutil.copy2(img_dir / file_name, yolo_img / file_name)

                image_id = len(coco["images"]) + 1
                coco["images"].append({"id": image_id, "file_name": file_name,
                                       "width": w, "height": h})
                ann = row["annotations"]
                yolo_lines = []
                for j, raw_cat in enumerate(ann["category_id"]):
                    if int(raw_cat) not in CATEGORY_MAP:
                        continue
                    cid, cname, _ = CATEGORY_MAP[int(raw_cat)]
                    bbox = ann["bbox"][j]
                    polys = mask_to_polygons(ann["segmentation"][j]["bytes"], bbox)
                    area = float(ann["area"][j])
                    coco["annotations"].append({
                        "id": ann_id, "image_id": image_id, "category_id": cid,
                        "bbox": [float(v) for v in bbox], "area": area,
                        "iscrowd": 0, "segmentation": polys,
                    })
                    ann_id += 1
                    cat_counts[cname] += 1
                    # YOLO 分割标签：归一化多边形
                    parts = [str(cid)]
                    for poly in polys:
                        for k in range(0, len(poly), 2):
                            parts.append(f"{poly[k]/w:.6f}")
                            parts.append(f"{poly[k+1]/h:.6f}")
                    yolo_lines.append(" ".join(parts))
                (yolo_lbl / f"{stem}.txt").write_text("\n".join(yolo_lines), "utf-8")
                n_pages += 1
            if args.limit is not None and n_pages >= args.limit:
                break
        if args.limit is not None and n_pages >= args.limit:
            break

    (coco_dir / "test.json").write_text(json.dumps(coco, ensure_ascii=False), "utf-8")
    names = {i: name for i, name in [(0, "text"), (1, "title"), (2, "list"),
                                     (3, "table"), (4, "figure")]}
    (OUT / "yolo" / "data.yaml").write_text(
        yaml.dump({"path": str(OUT / "yolo"), "train": "images/test",
                   "val": "images/test", "names": names}, sort_keys=False, allow_unicode=True),
        "utf-8",
    )
    report = {
        "source": "creative-graphic-design/PubLayNet validation",
        "license": "CDLA-Permissive-1.0",
        "shards": [f.name for f, _ in valid],
        "pages": n_pages, "skipped": n_skipped,
        "annotations": len(coco["annotations"]),
        "category_counts": cat_counts,
        "category_map_publaynet_to_doclaynet": {str(k): v[2] for k, v in CATEGORY_MAP.items()},
        "doclaynet_to_publaynet": DOCLAYNET_TO_PUBLAYNET,
        "note": "仅用于跨数据集泛化测试；类别映射在评测时显式执行，不混淆两套标签体系",
    }
    (OUT / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), "utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
