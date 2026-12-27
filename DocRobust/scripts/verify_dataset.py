"""
verify_dataset.py — DocRobust P0-1 独立数据完整性验证。

检查项：
  - COCO categories、image_id/file_name 唯一性、PNG 存在性与像素尺寸一致性
  - COCO bbox / segmentation 坐标范围、多边形有效性、类别范围
  - 文档级划分无泄漏（doc_id 不跨 train/val）
  - YOLO images 与 labels 一一对应、类别与坐标范围、多边形面积
  - 输出最终数据统计报告（JSON + Markdown）

用法：
  python scripts/verify_dataset.py --data-dir outputs/data_v2
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CATS = [
    (1, "Caption"), (2, "Footnote"), (3, "Formula"), (4, "List-item"),
    (5, "Page-footer"), (6, "Page-header"), (7, "Picture"),
    (8, "Section-header"), (9, "Table"), (10, "Text"), (11, "Title"),
]


def _poly_area(pts):
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def verify_coco(data_dir, report):
    coco_dir = data_dir / "coco"
    img_root = coco_dir / "images"
    cat_counter = Counter()
    doc_sets = {}
    splits = {}
    errors = []

    for split in ["train", "val"]:
        coco = json.loads((coco_dir / f"{split}.json").read_text("utf-8"))
        cats = coco["categories"]
        if [(c["id"], c["name"]) for c in cats] != EXPECTED_CATS:
            errors.append(f"{split}: categories 与官方 1-based 11 类不一致")
        ids = [im["id"] for im in coco["images"]]
        names = [im["file_name"] for im in coco["images"]]
        if len(ids) != len(set(ids)) or len(names) != len(set(names)):
            errors.append(f"{split}: image_id 或 file_name 存在重复")
        img_map = {im["id"]: im for im in coco["images"]}
        doc_sets[split] = set(im.get("doc_id", "") for im in coco["images"])

        # 校验 PNG 像素尺寸（抽样 + 全量文件存在）
        missing_files = 0
        dim_mismatch = 0
        for im in coco["images"]:
            fp = img_root / im["file_name"]
            if not fp.exists():
                missing_files += 1
                continue
            with Image.open(fp) as pil:
                if pil.size != (im["width"], im["height"]):
                    dim_mismatch += 1
        if missing_files:
            errors.append(f"{split}: 缺失 {missing_files} 张 PNG")
        if dim_mismatch:
            errors.append(f"{split}: {dim_mismatch} 张 PNG 尺寸与 COCO 不一致")

        bad_bbox = bad_seg = bad_cat = bad_imgref = 0
        for ann in coco["annotations"]:
            if ann["image_id"] not in img_map:
                bad_imgref += 1
                continue
            cid = ann["category_id"]
            if cid not in dict(EXPECTED_CATS):
                bad_cat += 1
                continue
            cat_counter[cid] += 1
            im = img_map[ann["image_id"]]
            w, h = im["width"], im["height"]
            x, y, bw, bh = ann["bbox"]
            if x < -1e-3 or y < -1e-3 or x + bw > w + 1e-3 or y + bh > h + 1e-3 or bw <= 0 or bh <= 0:
                bad_bbox += 1
            if not ann.get("segmentation"):
                bad_seg += 1
            else:
                for poly in ann["segmentation"]:
                    if len(poly) < 6 or len(poly) % 2 != 0:
                        bad_seg += 1
                        continue
                    xs, ys = poly[0::2], poly[1::2]
                    if (min(xs) < -1e-3 or max(xs) > w + 1e-3
                            or min(ys) < -1e-3 or max(ys) > h + 1e-3
                            or _poly_area(list(zip(xs, ys))) <= 1e-4):
                        bad_seg += 1
        for label, cnt in [("bbox", bad_bbox), ("segmentation", bad_seg),
                           ("category", bad_cat), ("image_ref", bad_imgref)]:
            if cnt:
                errors.append(f"{split}: {cnt} 个标注存在 {label} 异常")
        splits[split] = {
            "images": len(coco["images"]),
            "annotations": len(coco["annotations"]),
            "png_missing": missing_files,
            "png_dim_mismatch": dim_mismatch,
            "bad_bbox": bad_bbox,
            "bad_segmentation": bad_seg,
            "bad_category": bad_cat,
            "bad_image_ref": bad_imgref,
            "n_docs": len(doc_sets[split]),
        }

    leaked = sorted(doc_sets["train"] & doc_sets["val"])
    if leaked:
        errors.append(f"文档级划分泄漏：{len(leaked)} 个 doc_id 同时出现在 train/val")
    report["coco"] = splits
    report["doc_split_leak"] = len(leaked)
    report["category_distribution"] = {
        name: cat_counter.get(cid, 0) for cid, name in EXPECTED_CATS
    }
    return errors


def verify_yolo(data_dir, report):
    yolo_dir = data_dir / "yolo"
    errors = []
    splits = {}
    for split in ["train", "val"]:
        img_dir = yolo_dir / "images" / split
        lbl_dir = yolo_dir / "labels" / split
        imgs = {p.stem for p in img_dir.glob("*.png")}
        lbls = {p.stem for p in lbl_dir.glob("*.txt")}
        if imgs != lbls:
            errors.append(f"{split}: 图像与标签不匹配 (缺标签 {len(imgs - lbls)}, 缺图像 {len(lbls - imgs)})")
        n_inst = bad_cls = bad_coord = bad_poly = 0
        for p in lbl_dir.glob("*.txt"):
            for line in p.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    cls = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    bad_coord += 1
                    continue
                if not (0 <= cls <= 10):
                    bad_cls += 1
                if len(vals) < 6 or len(vals) % 2 != 0 or any(v < 0 or v > 1 for v in vals):
                    bad_coord += 1
                    continue
                if _poly_area(list(zip(vals[0::2], vals[1::2]))) <= 1e-10:
                    bad_poly += 1
                n_inst += 1
        for label, cnt in [("class", bad_cls), ("coord", bad_coord), ("polygon_area", bad_poly)]:
            if cnt:
                errors.append(f"{split}: {cnt} 个 YOLO 实例存在 {label} 异常")
        splits[split] = {"images": len(imgs), "labels": len(lbls),
                         "instances": n_inst, "bad_class": bad_cls,
                         "bad_coord": bad_coord, "bad_polygon_area": bad_poly}
    report["yolo"] = splits
    return errors


def write_markdown(data_dir, report):
    cats = report["category_distribution"]
    total = sum(cats.values())
    lines = [
        "# DocRobust 最终数据统计报告",
        "",
        f"生成时间：{report['captured_utc']}  ",
        f"数据源：DocLayNet v1.2（{report['n_shards']} 个完整分片，{report['n_shards'] * 964} 页原始页面）",
        "",
        "## 1. 划分与完整性",
        "",
        "| Split | 图像数 | 实例数 | 文档数 | PNG缺失 | 尺寸不符 | 坏bbox | 坏多边形 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ["train", "val"]:
        c, y = report["coco"][split], report["yolo"][split]
        lines.append(f"| {split} | {c['images']} | {c['annotations']} | {c['n_docs']} | "
                     f"{c['png_missing']} | {c['png_dim_mismatch']} | {c['bad_bbox']} | {c['bad_segmentation']} |")
    lines += [
        "",
        f"- 文档级划分泄漏文档数：**{report['doc_split_leak']}**（seed=42，val_ratio=0.2）",
        f"- YOLO 图像/标签一一对应：{report['yolo']['train']['images'] == report['yolo']['train']['labels']} "
        f"/ {report['yolo']['val']['images'] == report['yolo']['val']['labels']}",
        f"- 异常检查结果：{'全部通过' if not report['errors'] else str(len(report['errors'])) + ' 项异常'}",
        "",
        "## 2. 类别分布（长尾统计）",
        "",
        "| category_id | 类别 | 实例数 | 占比 |",
        "|---:|---|---:|---:|",
    ]
    for cid, name in EXPECTED_CATS:
        n = cats[name]
        lines.append(f"| {cid} | {name} | {n} | {n / total * 100:.3f}% |")
    lines += [
        "",
        f"合计 **{total}** 个实例。最长尾类别与最常见类别之比：",
        f"Text({cats['Text']}) / Title({cats['Title']}) = "
        f"{cats['Text'] / max(cats['Title'], 1):.1f}×。"
        f"极端长尾类别为 Title({cats['Title']})、Footnote({cats['Footnote']})、"
        f"Formula({cats['Formula']}，占比 {cats['Formula'] / total * 100:.3f}%)；"
        f"Formula 在补齐缺失分片后已有 {cats['Formula']} 例，具备基本独立统计条件，"
        f"I4 仍须报告其类别 AP 的方差与置信区间。",
        "",
        "## 3. 坐标修复记录",
        "",
        f"- 坐标裁剪（COCO 层）：bbox 裁剪 {report['prepare_stats'].get('bbox_clipped', 0)} 个，"
        f"多边形顶点裁剪 {report['prepare_stats'].get('polygon_vertices_clipped', 0)} 个，"
        f"多边形回退 bbox {report['prepare_stats'].get('polygon_fallback_bbox', 0)} 个。",
        f"- 坐标裁剪（YOLO 层）：多边形裁剪 {report['yolo_stats'].get('polys_clipped', 0)} 个，"
        f"顶点裁剪 {report['yolo_stats'].get('vertices_clipped', 0)} 个，"
        f"回退 bbox {report['yolo_stats'].get('poly_fallback_bbox', 0)} 个。",
        "- 异常样本逐条记录于 `logs/anomalies.jsonl` 与 `logs/yolo_anomalies.jsonl`，未静默删除。",
        "",
    ]
    (data_dir / "dataset_statistics.md").write_text("\n".join(lines), "utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "outputs" / "data_v2"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir

    report = {"captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    prep = data_dir / "data_validation_report.json"
    yolo_rep = data_dir / "yolo_conversion_report.json"
    report["prepare_stats"] = json.loads(prep.read_text("utf-8")) if prep.exists() else {}
    report["yolo_stats"] = json.loads(yolo_rep.read_text("utf-8")) if yolo_rep.exists() else {}
    report["n_shards"] = len(report["prepare_stats"].get("shard_names", []))

    errors = verify_coco(data_dir, report)
    errors += verify_yolo(data_dir, report)
    report["errors"] = errors
    report["passed"] = len(errors) == 0

    out_path = data_dir / "dataset_integrity_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    write_markdown(data_dir, report)
    print(json.dumps({"passed": report["passed"], "errors": errors,
                      "coco": report["coco"], "yolo": report["yolo"],
                      "doc_split_leak": report["doc_split_leak"]},
                     ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
