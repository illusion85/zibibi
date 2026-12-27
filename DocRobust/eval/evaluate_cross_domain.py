"""evaluate_cross_domain.py — DocLayNet 训练模型 → PubLayNet 跨域泛化评测。

严格声明：只做跨数据集测试（训练集合 = DocLayNet 20% 子集，测试集 = PubLayNet validation），
不做跨域训练，也不把两套类别体系直接混淆。

评测时显式执行类别重映射（DocLayNet 0-based -> PubLayNet 0-based）：
    Text(9)->text(0), Title(10)->title(1), List-item(3)->list(2),
    Table(8)->table(3), Picture(6)->figure(4)
不属于这 5 类的预测直接丢弃，并在报告中记录丢弃比例。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

from eval.evaluate_coco import evaluate_coco, yolo_preds_to_coco
from scripts.prepare_publaynet import DOCLAYNET_TO_PUBLAYNET, CATEGORY_MAP

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="DocLayNet 训练得到的 YOLO 权重 .pt")
    ap.add_argument("--limit", type=int, default=None, help="最多评测页数")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    pub_dir = OUT / "publaynet"
    gt_path = pub_dir / "coco" / "test.json"
    gt = json.loads(gt_path.read_text("utf-8"))
    images = gt["images"]
    if args.limit:
        images = images[:args.limit]
    img_ids = [im["id"] for im in images]
    file_to_id = {im["file_name"]: im["id"] for im in images}

    model = YOLO(args.weights)
    t0 = time.time()
    preds = []
    dropped = 0
    kept = 0
    for im in images:
        r = model.predict(
            str(pub_dir / "images" / im["file_name"]),
            conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False,
        )[0]
        dets = []
        if r.boxes is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            for b, s, c in zip(boxes, scores, classes):
                if int(c) not in DOCLAYNET_TO_PUBLAYNET:
                    dropped += 1
                    continue
                det = {
                    "bbox": [float(v) for v in b], "score": float(s),
                    "category_id": DOCLAYNET_TO_PUBLAYNET[int(c)],
                }
                dets.append(det)
                kept += 1
        preds.append(dets)
    elapsed = round(time.time() - t0, 1)

    results = yolo_preds_to_coco(preds, img_ids, [0, 1, 2, 3, 4])
    tag = args.tag or Path(args.weights).stem
    pred_file = OUT / "metrics" / f"cross_domain_preds_{tag}.json"
    pred_file.write_text(json.dumps(results), "utf-8")

    # 用完整（未截断）的 GT 评测，只在指定子集上生成 predictions -> COCOeval 自动按 image_id 匹配
    bbox_stats = evaluate_coco(gt_path, results, iou_type="bbox")
    record = {
        "weights": str(args.weights), "tag": tag,
        "train_dataset": "DocLayNet v1.2 (20% subset, seed=42)",
        "test_dataset": "PubLayNet validation (cross-domain test only, no cross-domain training)",
        "num_test_pages": len(images), "elapsed_seconds": elapsed,
        "predictions_kept_after_category_mapping": kept,
        "predictions_dropped_unmapped_classes": dropped,
        "dropped_ratio": round(dropped / max(kept + dropped, 1), 4),
        "category_mapping": {str(k): v for k, v in DOCLAYNET_TO_PUBLAYNET.items()},
        "bbox_metrics": bbox_stats,
    }
    out_path = OUT / "metrics" / f"cross_domain_{tag}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
