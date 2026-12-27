"""
run_drbench.py — DocRobust DR-Bench 端到端鲁棒性评测入口。

流程：加载 COCO val.json + 同一批测试页 → 干净图像基线推理 → 10 种退化 × 4 强度
      → 同一模型权重固定推理 → pycocotools 计算真实 mAP → 矩阵 / RBA / mRD_pct / 热力图。

用法：
  # 链路验证（20 页 × 2 退化 × 2 强度）
  python scripts/run_drbench.py --weights outputs/runs/smoke05/weights/best.pt --limit 20 \
      --degradations gaussian_noise,jpeg_compression --levels 1,4 --tag smoke_check
  # 完整评测
  python scripts/run_drbench.py --weights outputs/runs/yolov8n_base/weights/best.pt --tag yolov8n_base
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from degradations.drbench import load_cfg, run_drbench

OUT = ROOT / "outputs"


def load_val_pages(gt_json, images_dir, limit=None, seed=42):
    """懒加载验证页：只保留元信息与图片路径，不载入像素（避免 4436 张 1025x1025x3
    全量驻留内存导致 OOM）。实际像素在推理时按需读取。"""
    gt = json.loads(Path(gt_json).read_text("utf-8"))
    img_by_id = {im["id"]: im for im in gt["images"]}
    anns_by_id = {}
    for a in gt["annotations"]:
        anns_by_id.setdefault(a["image_id"], []).append(a)

    ids = sorted(img_by_id.keys())
    if limit is not None and limit < len(ids):
        rng = np.random.RandomState(seed)
        ids = sorted(rng.choice(ids, size=limit, replace=False).tolist())

    pages = []
    for iid in ids:
        info = img_by_id[iid]
        fp = Path(images_dir) / info["file_name"]
        if not fp.exists():
            continue
        pages.append({
            "image_id": iid,
            "file_name": info["file_name"],
            "width": info["width"],
            "height": info["height"],
            "annotations": anns_by_id.get(iid, []),
            "image_path": str(fp),
        })
    return pages, gt


def _read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_yolo_predict_fn(weights, imgsz=800, conf=0.001, device="0", iou=0.7,
                         with_segmentation=False):
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def predict_fn(image_rgb):
        # Ultralytics 接收 numpy ndarray 时默认按 OpenCV BGR 顺序处理，需将 RGB 转为 BGR
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        r = model.predict(source=image_bgr, imgsz=imgsz, conf=conf, iou=iou,
                          device=device, verbose=False)[0]
        dets = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            # 仅当需要 segm 评测时才转多边形，避免 bbox 评测下多余的内存分配
            seg_list = None
            if with_segmentation and r.masks is not None and hasattr(r.masks, "xy"):
                seg_list = r.masks.xy
            for i in range(len(xyxy)):
                d = {"bbox": xyxy[i].tolist(), "score": float(scores[i]),
                     "category_id": int(clss[i])}
                if seg_list is not None:
                    poly = np.asarray(seg_list[i], dtype=float)
                    if len(poly) >= 3:
                        d["segmentation"] = [[round(float(v), 2) for v in poly.reshape(-1)]]
                dets.append(d)
        return dets

    return predict_fn, model


def plot_heatmap(result, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = result["matrix"]
    degs = list(matrix.keys())
    levels = sorted({lv for d in matrix.values() for lv in d.keys()}, key=lambda x: int(x))
    arr = np.array([[matrix[d].get(lv, np.nan) for lv in levels] for d in degs])
    fig, ax = plt.subplots(figsize=(max(8, len(levels) * 1.2), max(6, len(degs) * 0.45)))
    im = ax.imshow(arr, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"L{lv}" for lv in levels])
    ax.set_yticks(range(len(degs)))
    ax.set_yticklabels(degs)
    for i in range(len(degs)):
        for j in range(len(levels)):
            v = arr[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"DR-Bench mAP Heatmap | {result['model']} | clean={result['clean_map']:.3f}")
    fig.colorbar(im, ax=ax, label="mAP@0.5:0.95")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gt", default=str(OUT / "data_v2" / "coco" / "val.json"))
    ap.add_argument("--images-dir", default=str(OUT / "data_v2" / "coco" / "images"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--degradations", default=None, help="逗号分隔，默认全部 10 类")
    ap.add_argument("--levels", default=None, help="逗号分隔，默认 1,2,3,4")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="drbench")
    ap.add_argument("--save-preds", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg()
    degs = args.degradations.split(",") if args.degradations else None
    levels = [int(x) for x in args.levels.split(",")] if args.levels else None

    t0 = time.time()
    pages, gt = load_val_pages(args.gt, args.images_dir, limit=args.limit, seed=args.seed)
    print(f"[load] {len(pages)} 页验证图像, 耗时 {time.time() - t0:.1f}s")
    predict_fn, model = make_yolo_predict_fn(
        args.weights, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device,
        with_segmentation=False,  # DR-Bench 仅做 bbox 评测，避免 seg 转换内存溢出
    )
    n_params = sum(p.numel() for p in model.model.parameters())

    result = run_drbench(
        model_name=args.tag, predict_fn=predict_fn, val_pages=pages, cfg=cfg, gt_coco=gt,
        seed=args.seed, degradations=degs, levels=levels, iou_type="bbox",
        save_preds=args.save_preds,
    )
    result["weights"] = str(args.weights)
    result["n_params"] = n_params
    result["imgsz"] = args.imgsz
    result["total_seconds"] = round(time.time() - t0, 1)
    out_json = OUT / "metrics" / f"drbench_{args.tag}.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    fig_path = OUT / "figs" / f"drbench_heatmap_{args.tag}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plot_heatmap(result, fig_path)
    print(f"[done] {result['total_seconds']}s -> {out_json} / {fig_path}")
    print(json.dumps({"clean_map": result["clean_map"],
                      "robustness": result["robustness"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
