"""
evaluate_coco.py — DocRobust 真实 COCO mAP 评测（基于 pycocotools）。

提供：
  - evaluate_coco(gt_json, pred_json, iou_type='bbox'): 计算 mAP/mAP50/mAP50-95/每类 AP
  - yolo_preds_to_coco(preds, image_ids, cat_ids): 把模型预测转成 COCO results 格式
  - evaluate_predictions(gt_json, preds, image_ids, iou_type): 一步完成转换 + 评测

严禁估算指标：全部由 COCOeval 基于真实预测与真值计算。
"""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]


def yolo_preds_to_coco(preds, image_ids, cat_ids):
    """preds: list of list of dict {bbox:[x1,y1,x2,y2], score, category_id(0-based或1-based), segmentation: optional}
    cat_ids: COCO categories 按 YOLO class 顺序排列的真实 id（DocLayNet 为 [1..11]）。
    """
    results = []
    for img_id, dets in zip(image_ids, preds):
        for d in dets:
            cid = int(d["category_id"])
            # ultralytics 输出 0-based；若已为 1-based 且不在 0..len(cat_ids)-1 范围则保持
            if 0 <= cid < len(cat_ids):
                real_cid = cat_ids[cid]
            elif cid in cat_ids:
                real_cid = cid
            else:
                continue
            x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
            w, h = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
            if w <= 0 or h <= 0:
                continue
            item = {
                "image_id": int(img_id),
                "category_id": int(real_cid),
                "bbox": [x1, y1, w, h],
                "score": float(d["score"]),
            }
            if d.get("segmentation"):
                item["segmentation"] = d["segmentation"]
            results.append(item)
    return results


def evaluate_coco(gt_json, pred_json, iou_type="bbox", verbose=False):
    """用 pycocotools 计算真实 COCO mAP。pred_json 为 COCO results 列表或含该列表的文件。"""
    coco_gt = COCO(str(gt_json))
    if isinstance(pred_json, (str, Path)):
        preds = json.loads(Path(pred_json).read_text("utf-8"))
    else:
        preds = pred_json
    if not preds:
        return {"map": 0.0, "map50": 0.0, "map75": 0.0,
                "per_class_ap": {}, "n_preds": 0, "iou_type": iou_type}
    coco_dt = coco_gt.loadRes(preds)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    # stats 由 summarize() 填充；非 verbose 时静默输出
    if verbose:
        coco_eval.summarize()
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.summarize()
    stats = coco_eval.stats  # [mAP@.5:.95, mAP@.5, mAP@.75, ...]
    cat_ids = coco_gt.getCatIds()
    per_class_ap = {}
    per_class_ap50 = {}
    for i, cid in enumerate(cat_ids):
        # mAP@.5:.95：跨全部 IoU 阈值取均值，过滤无效条目 (-1)
        p_all = coco_eval.eval["precision"][:, :, i, 0, 2]
        valid_all = p_all[p_all > -1]
        ap = float(valid_all.mean()) if valid_all.size > 0 else 0.0
        per_class_ap[str(cid)] = round(ap, 5) if np.isfinite(ap) else 0.0

        # AP@0.50：IoU=0.50 单阈值，兼容历史 AP50 逐类对比口径
        p_50 = coco_eval.eval["precision"][0, :, i, 0, 2]
        valid_50 = p_50[p_50 > -1]
        ap50 = float(valid_50.mean()) if valid_50.size > 0 else 0.0
        per_class_ap50[str(cid)] = round(ap50, 5) if np.isfinite(ap50) else 0.0
    return {
        "map": round(float(stats[0]), 5),
        "map50": round(float(stats[1]), 5),
        "map75": round(float(stats[2]), 5),
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "n_preds": len(preds),
        "iou_type": iou_type,
    }


def evaluate_predictions(gt_json, preds, image_ids, iou_type="bbox", verbose=False):
    gt = json.loads(Path(gt_json).read_text("utf-8"))
    cat_ids = [c["id"] for c in sorted(gt["categories"], key=lambda x: x["id"])]
    coco_preds = yolo_preds_to_coco(preds, image_ids, cat_ids)
    return evaluate_coco(gt_json, coco_preds, iou_type=iou_type, verbose=verbose)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--iou-type", default="bbox", choices=["bbox", "segm"])
    args = ap.parse_args()
    print(json.dumps(evaluate_coco(args.gt, args.pred, args.iou_type, verbose=True),
                     ensure_ascii=False, indent=2))
