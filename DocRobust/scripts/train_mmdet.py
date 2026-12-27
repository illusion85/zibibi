"""
train_mmdet.py — DocRobust MMDetection 3.3.0 训练入口（Faster R-CNN / Mask R-CNN / RTMDet-Ins）。

使用官方 v3.3.0 configs（configs/mmdet/，经 gh-proxy 下载）与 COCO 格式数据
（outputs/data_v2/coco/），DocLayNet 1-based 类别 ID (1..11) 与 mmdet 原生 COCO 约定一致。

支持 --fraction 构建独立 COCO 子集（硬链接图像），与 YOLO 分支保持同一抽样口径。

用法：
  python scripts/train_mmdet.py --config configs/mmdet/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py \
      --weights weights/mask_rcnn_r50_fpn_1x_coco.pth --fraction 0.2 --epochs 20 --name maskrcnn_base
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"


def build_coco_subset(src_coco_dir: Path, fraction: float, seed: int) -> Path:
    """按 seed 从 train/val 各抽 fraction，生成独立 COCO 子集（硬链接图像）。"""
    assert 0 < fraction < 1.0
    dst = OUT / "subsets" / f"coco_frac{fraction:.3f}_seed{seed}"
    if (dst / "train.json").exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for split in ["train", "val"]:
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        coco = json.loads((src_coco_dir / f"{split}.json").read_text("utf-8"))
        img_ids = [im["id"] for im in coco["images"]]
        n = max(1, int(len(img_ids) * fraction))
        chosen_ids = set(rng.sample(img_ids, n))
        new_images = []
        for im in coco["images"]:
            if im["id"] not in chosen_ids:
                continue
            src = src_coco_dir / "images" / im["file_name"]
            dst_img = dst / "images" / split / im["file_name"]
            if not dst_img.exists():
                try:
                    os.link(src, dst_img)
                except OSError:
                    shutil.copy2(src, dst_img)
            im = dict(im)
            im["file_name"] = str(dst_img)
            new_images.append(im)
        new_anns = [a for a in coco["annotations"] if a["image_id"] in chosen_ids]
        (dst / f"{split}.json").write_text(
            json.dumps({"info": coco.get("info", {}), "categories": coco["categories"],
                        "images": new_images, "annotations": new_anns}), "utf-8"
        )
        print(f"[subset] {split}: {len(new_images)} 图 / {len(new_anns)} 实例")
    return dst


def build_cfg(args, data_dir, name):
    from mmengine.config import Config

    cfg = Config.fromfile(str(args.config))
    cfg.work_dir = str(OUT / "runs" / name)
    cfg.seed = args.seed
    cfg.randomness = {"seed": args.seed}
    if hasattr(cfg, "env_cfg"):
        cfg.env_cfg.cudnn_benchmark = False
        cfg.env_cfg.deterministic = True

    # 类别数（11 类，MMDetection 3.x 需设置在 roi_head.bbox_head / mask_head 或 bbox_head）
    doclaynet_classes = (
        "Caption", "Footnote", "Formula", "List-item", "Page-footer",
        "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
    )
    if hasattr(cfg.model, "roi_head") and cfg.model.roi_head is not None:
        if hasattr(cfg.model.roi_head, "bbox_head") and cfg.model.roi_head.bbox_head is not None:
            bh = cfg.model.roi_head.bbox_head
            if isinstance(bh, list):
                for h in bh:
                    h.num_classes = len(doclaynet_classes)
            else:
                bh.num_classes = len(doclaynet_classes)
        if hasattr(cfg.model.roi_head, "mask_head") and cfg.model.roi_head.mask_head is not None:
            mh = cfg.model.roi_head.mask_head
            if isinstance(mh, list):
                for h in mh:
                    h.num_classes = len(doclaynet_classes)
            else:
                mh.num_classes = len(doclaynet_classes)
    elif hasattr(cfg.model, "bbox_head") and cfg.model.bbox_head is not None:
        cfg.model.bbox_head.num_classes = len(doclaynet_classes)

    # 数据集路径与 metainfo
    for split in ["train", "val"]:
        loader = cfg[f"{split}_dataloader"]
        loader.dataset.type = "CocoDataset"
        loader.dataset.metainfo = {"classes": doclaynet_classes}
        loader.dataset.ann_file = str(data_dir / f"{split}.json")
        loader.dataset.data_prefix = {"img": ""}
        loader.dataset.pipeline[0].type = "LoadImageFromFile"
    if hasattr(cfg, "test_dataloader"):
        cfg.test_dataloader.dataset.type = "CocoDataset"
        cfg.test_dataloader.dataset.metainfo = {"classes": doclaynet_classes}
        cfg.test_dataloader.dataset.ann_file = str(data_dir / "val.json")
        cfg.test_dataloader.dataset.data_prefix = {"img": ""}
    cfg.train_dataloader.batch_size = args.batch
    cfg.val_dataloader.batch_size = 1
    cfg.test_dataloader.batch_size = 1

    # 输入尺寸：统一短边 imgsz，长边保持 1333/800 比例；直接修改 dataloader 内实际生效的 pipeline
    for split in ["train", "val", "test"]:
        pipeline = cfg[f"{split}_dataloader"].dataset.pipeline
        for t in pipeline:
            if t.type == "Resize":
                t.scale = (int(args.imgsz * 1333 / 800), args.imgsz)  # mmdet 为 (max, min)
                t.keep_ratio = True

    # 优化器与调度对齐 configs/base.yaml（使用 MMEngine 合法调度器名称与参数）
    cfg.optim_wrapper.optimizer.type = "AdamW"
    cfg.optim_wrapper.optimizer.lr = args.lr
    cfg.optim_wrapper.optimizer.weight_decay = 1e-4
    warmup_epochs = min(2, max(1, args.epochs - 1))
    cfg.param_scheduler = [
        {"type": "LinearLR", "start_factor": 0.1, "by_epoch": True,
         "begin": 0, "end": warmup_epochs},
        {"type": "CosineAnnealingLR", "by_epoch": True,
         "begin": warmup_epochs, "end": args.epochs, "eta_min": args.lr * 0.01},
    ]
    cfg.train_cfg.max_epochs = args.epochs
    cfg.train_cfg.type = "EpochBasedTrainLoop"
    cfg.train_cfg.val_interval = 1
    cfg.default_hooks.checkpoint.interval = 1
    cfg.default_hooks.checkpoint.max_keep_ckpts = 2
    cfg.default_hooks.logger.interval = 10

    if args.weights:
        cfg.load_from = str(args.weights)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", default=str(OUT / "data_v2" / "coco"))
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    if args.fraction < 1.0:
        data_dir = build_coco_subset(data_dir, args.fraction, args.seed)

    name = args.name or f"{Path(args.config).stem}_f{args.fraction:.2f}_s{args.seed}"
    cfg = build_cfg(args, data_dir, name)
    (OUT / "runs" / name).mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / name / "train_args.json").write_text(json.dumps({
        "cli": vars(args), "resolved_data_dir": str(data_dir),
        "config": str(args.config), "is_smoke": args.fraction < 1.0 or args.epochs <= 3,
    }, ensure_ascii=False, indent=2), "utf-8")

    from mmengine.runner import Runner
    t0 = time.time()
    runner = Runner.from_cfg(cfg)
    runner.train()
    elapsed = round(time.time() - t0, 1)

    record = {
        "model": Path(args.config).stem, "config": str(args.config),
        "weights": args.weights, "epochs": args.epochs, "batch": args.batch,
        "imgsz": args.imgsz, "lr": args.lr, "seed": args.seed,
        "fraction": args.fraction, "train_seconds": elapsed,
        "status": "ok", "run_dir": str(OUT / "runs" / name),
    }
    metrics_dir = OUT / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"mmdet_{name}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), "utf-8"
    )
    print(f"[done] {elapsed}s -> {metrics_dir / f'mmdet_{name}.json'}")


if __name__ == "__main__":
    main()
