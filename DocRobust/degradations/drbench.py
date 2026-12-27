"""
DR-Bench 评测：复现并扩展 RoDLA (arXiv:2403.14442, CVPR 2024) 的鲁棒性协议。

指标定义必须严格区分（禁止混称）：
  【本项目自定义扩展指标】
    - RBA  = mean(退化后 mAP) / 干净 mAP          ↑ 越高越鲁棒
    - mRD_pct = (干净 mAP - mean(退化后 mAP)) / 干净 mAP × 100   ↓ 越低越鲁棒
  【RoDLA 原文指标】
    - mPE_p = 1/(N*M*K) * Σ_s (Σ_i f^i_{s,p} + Σ_g D^g_{s,p})
      其中 f 为 MS-SSIM / CW-SSIM 等 IQA 分数（0-100 量级），
      D^g 为参考基线模型（如 Faster R-CNN）在强度 s 下的 mAP 下降（百分点），
      N=强度数，M=IQA 方法数，K=参考模型数。
    - RD_p  = ΔmAP_p / mPE_p，mRD = mean_p(RD_p)   ↓ 越低越鲁棒
      原文 mRD 依赖 mPE，未提供 mPE 时 rodla_mrd 返回 None，不得用 mRD_pct 冒充。

所有 mAP 由 eval/evaluate_coco.py 基于 pycocotools 与真实推理结果计算，禁止估算。
"""
import json
import time
from pathlib import Path

import numpy as np
import yaml

from degradations.degrade import (
    DEGRADATIONS,
    degrade,
    get_perspective_matrix,
    transform_coco_bbox_perspective,
)
from eval.evaluate_coco import evaluate_coco, yolo_preds_to_coco

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load_cfg():
    return yaml.safe_load((ROOT / "configs" / "base.yaml").read_text("utf-8"))


def compute_robustness_metrics(clean_ap, degraded_aps, mpe_by_deg_level=None):
    """计算 RBA、mRD_pct（自定义）与 RoDLA 原文 mRD（需提供 mPE）。

    clean_ap: 干净 mAP
    degraded_aps: {degradation: {level: mAP}}
    mpe_by_deg_level: {degradation: {level: mPE}}，按 RoDLA 原文公式计算得到
    """
    all_maps = []
    per_deg_avg = {}
    for deg, lv_map in degraded_aps.items():
        vals = [float(v) for v in lv_map.values()]
        per_deg_avg[deg] = float(np.mean(vals)) if vals else 0.0
        all_maps.extend(vals)
    avg_degraded = float(np.mean(all_maps)) if all_maps else 0.0
    rba = avg_degraded / clean_ap if clean_ap > 0 else 0.0
    mrd_pct = (clean_ap - avg_degraded) / clean_ap * 100.0 if clean_ap > 0 else 0.0

    # RoDLA 原文 mRD = mean_p(ΔmAP_p / mPE_p)，其中 ΔmAP_p 为各强度平均性能下降
    rodla_rd = {}
    if mpe_by_deg_level:
        for deg, lv_map in degraded_aps.items():
            rd_vals = []
            for lv, ap in lv_map.items():
                mpe = mpe_by_deg_level.get(deg, {}).get(lv)
                if mpe is not None and mpe > 0:
                    rd_vals.append(max(clean_ap - float(ap), 0.0) / float(mpe))
            if rd_vals:
                rodla_rd[deg] = float(np.mean(rd_vals))
    rodla_mrd = float(np.mean(list(rodla_rd.values()))) if rodla_rd else None

    return {
        "clean_map": clean_ap,
        "avg_degraded_map": avg_degraded,
        "rba": round(rba, 5),
        "mrd_pct": round(mrd_pct, 5),
        "rodla_mrd": round(rodla_mrd, 5) if rodla_mrd is not None else None,
        "rodla_rd_by_degradation": rodla_rd,
        "per_degradation_avg": per_deg_avg,
        "metric_notes": {
            "rba": "本项目自定义：退化平均 mAP / 干净 mAP，越高越鲁棒",
            "mrd_pct": "本项目自定义：相对 mAP 下降百分比，越低越鲁棒；非 RoDLA 原文 mRD",
            "rodla_mrd": ("RoDLA 原文定义 mean(ΔmAP/mPE)，越低越鲁棒"
                          if rodla_mrd is not None else
                          "未提供 mPE（MS-SSIM/CW-SSIM + 参考基线下降），不计算原文 mRD"),
        },
    }


def _build_subset_gt(val_pages, categories, deg_name=None, level=None, seed=42):
    """从页列表构造仅含被测样本的 COCO GT dict；透视退化时同步变换 GT 框以保持坐标对齐。"""
    images = [{
        "id": p["image_id"], "file_name": p.get("file_name", f"{p['image_id']}.png"),
        "width": p["width"], "height": p["height"],
    } for p in val_pages]
    anns = []
    for p in val_pages:
        M = None
        if deg_name == "perspective" and level is not None:
            M = get_perspective_matrix(p["height"], p["width"], level, seed=seed)
        for a in p["annotations"]:
            ann = {**a, "image_id": p["image_id"]}
            if M is not None and "bbox" in ann:
                new_bbox = transform_coco_bbox_perspective(ann["bbox"], M, p["width"], p["height"])
                if new_bbox[2] <= 0 or new_bbox[3] <= 0:
                    continue
                ann["bbox"] = new_bbox
                ann["area"] = float(new_bbox[2] * new_bbox[3])
            anns.append(ann)
    return {"info": {}, "categories": categories, "images": images, "annotations": anns}


def _load_image_rgb(p):
    """按需读取一页的 RGB 像素（兼容懒加载 page 与内存 page 两种结构）。"""
    if "image" in p and p["image"] is not None:
        return p["image"]
    import cv2
    img = cv2.imread(p["image_path"])
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _evaluate(predict_fn, val_pages, gt_coco, iou_type="bbox", save_pred_path=None,
              deg_name=None, level=None, seed=42):
    """用 pycocotools 计算真实 COCO mAP（禁止估算）。

    逐页读取并推理，不一次性持有全部像素，避免 OOM。
    """
    sub_gt = _build_subset_gt(
        val_pages, gt_coco["categories"], deg_name=deg_name, level=level, seed=seed
    )
    tmp_gt = OUT / "metrics" / "_drbench_tmp_gt.json"
    tmp_gt.parent.mkdir(parents=True, exist_ok=True)
    tmp_gt.write_text(json.dumps(sub_gt), "utf-8")

    preds = []
    for p in val_pages:
        img = _load_image_rgb(p)
        if img is None:
            preds.append([])
            continue
        if deg_name is not None:
            img = degrade(img, deg_name, level, seed=seed)
        preds.append(predict_fn(img))
    cat_ids = [c["id"] for c in sorted(sub_gt["categories"], key=lambda x: x["id"])]
    coco_preds = yolo_preds_to_coco(preds, [p["image_id"] for p in val_pages], cat_ids)
    if save_pred_path:
        Path(save_pred_path).write_text(json.dumps(coco_preds), "utf-8")
    res = evaluate_coco(tmp_gt, coco_preds, iou_type=iou_type)
    return {"map": res["map"], "map50": res["map50"], "per_class_ap": res["per_class_ap"],
            "n_preds": res["n_preds"]}


def run_drbench(model_name, predict_fn, val_pages, cfg, gt_coco, seed=42,
                degradations=None, levels=None, iou_type="bbox",
                save_preds=False, mpe_by_deg_level=None):
    """对单模型跑完整 DR-Bench。

    val_pages: list of {image_id, image_path 或 image, width, height, annotations:[COCO ann]}
    gt_coco: 完整 COCO GT dict（提供 categories）
    """
    degradations = degradations or cfg["innovations"]["dr_bench"]["degradations"]
    levels = levels or cfg["innovations"]["dr_bench"]["levels"]
    OUT.joinpath("metrics").mkdir(parents=True, exist_ok=True)

    clean_res = _evaluate(predict_fn, val_pages, gt_coco, iou_type=iou_type,
                          save_pred_path=OUT / "metrics" / f"drbench_{model_name}_clean_pred.json"
                          if save_preds else None)
    clean_ap = clean_res["map"]

    matrix = {deg: {} for deg in degradations}
    matrix_map50 = {deg: {} for deg in degradations}
    for deg in degradations:
        for lv in levels:
            r = _evaluate(predict_fn, val_pages, gt_coco, iou_type=iou_type,
                          deg_name=deg, level=lv, seed=seed,
                          save_pred_path=OUT / "metrics" / f"drbench_{model_name}_{deg}_L{lv}_pred.json"
                          if save_preds else None)
            matrix[deg][str(lv)] = r["map"]
            matrix_map50[deg][str(lv)] = r["map50"]

    robust = compute_robustness_metrics(clean_ap, matrix, mpe_by_deg_level=mpe_by_deg_level)
    result = {
        "model": model_name,
        "n_test_pages": len(val_pages),
        "iou_type": iou_type,
        "clean": clean_res,
        "clean_map": clean_ap,
        "matrix": matrix,
        "matrix_map50": matrix_map50,
        "robustness": robust,
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(OUT / "metrics" / f"drbench_{model_name}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


if __name__ == "__main__":
    cfg = load_cfg()
    print("DR-Bench 退化清单:", cfg["innovations"]["dr_bench"]["degradations"])
    print("强度:", cfg["innovations"]["dr_bench"]["levels"])
    print("自定义指标: RBA, mRD_pct；RoDLA 原文 mRD 需提供 mPE，不混称。")
