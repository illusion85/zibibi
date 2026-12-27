"""
train_yolo_seg.py — DocRobust YOLOv8-seg 训练入口（P0-2 + 创新模块注入）。

基础参数：--fraction --epochs --batch --imgsz --seed --model --data --device
  --fraction <1.0 时按 seed 构建独立子集（硬链接图像 + 复制标签），
  仅用于 smoke test 验证工程链路，其结果不得作为正式实验结论。

创新模块（可选，控制变量实验）：
  --dat / --dat-mode progressive|fixed|uniform : I2 退化感知课程增广
  --ltc                                       : I4 长尾类别有效样本数校准
  --bkd --bkd-teacher <weights.pt>            : I3 边界知识蒸馏（教师须与学生在 DocLayNet 上同类别）

统一协议来自 configs/base.yaml，实际偏离项写入 run 目录的 train_args.json。

用法：
  python scripts/train_yolo_seg.py --fraction 0.05 --epochs 2 --name smoke05
  python scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --name yolov8n_base
  python scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --dat --name yolov8n_dat
  python scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --ltc --name yolov8n_ltc
  python scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --bkd \
      --bkd-teacher outputs/runs/yolov8s_base/weights/best.pt --name yolov8n_bkd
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


def build_subset(src_yolo_dir: Path, fraction: float, seed: int) -> Path:
    """按 seed 从 train/val 各抽样 fraction，生成独立子集目录（硬链接图像）。"""
    assert 0 < fraction < 1.0
    dst = OUT / "subsets" / f"frac{fraction:.3f}_seed{seed}"
    if dst.exists():
        return dst
    rng = random.Random(seed)
    src_cfg = yaml.safe_load((src_yolo_dir / "data.yaml").read_text("utf-8"))
    names = src_cfg["names"]
    new_cfg = {"path": str(dst), "train": "images/train", "val": "images/val", "names": names}

    for split in ["train", "val"]:
        src_imgs = sorted((src_yolo_dir / "images" / split).glob("*.png"))
        n = max(1, int(len(src_imgs) * fraction))
        chosen = rng.sample(src_imgs, n)
        img_out = dst / "images" / split
        lbl_out = dst / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for p in chosen:
            try:
                os.link(p, img_out / p.name)
            except OSError:
                shutil.copy2(p, img_out / p.name)
            lbl = src_yolo_dir / "labels" / split / f"{p.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, lbl_out / lbl.name)
        print(f"[subset] {split}: {n}/{len(src_imgs)} 张图像")

    (dst / "data.yaml").write_text(
        yaml.dump(new_cfg, sort_keys=False, allow_unicode=True), "utf-8"
    )
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n-seg")
    ap.add_argument("--data", default=str(OUT / "data_v2" / "yolo" / "data.yaml"))
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="训练集抽样比例（仅用于 smoke test，<1.0）")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    # I2 DAT
    ap.add_argument("--dat", action="store_true", help="启用 I2 退化感知课程增广")
    ap.add_argument("--dat-mode", default="progressive", choices=["progressive", "fixed", "uniform"])
    ap.add_argument("--dat-p", type=float, default=0.5)
    ap.add_argument("--dat-fixed-level", type=int, default=2)
    ap.add_argument("--dat-degradations", default=None,
                    help="逗号分隔的退化类型子集，默认全部 10 类")
    # I4 LTC
    ap.add_argument("--ltc", action="store_true", help="启用 I4 长尾类别有效样本数校准")
    ap.add_argument("--ltc-beta", type=float, default=0.999)
    ap.add_argument("--ltc-max-weight", type=float, default=5.0)
    # I3 BKD
    ap.add_argument("--bkd", action="store_true", help="启用 I3 边界知识蒸馏")
    ap.add_argument("--bkd-teacher", default=None, help="教师模型权重 .pt（已在 DocLayNet 上训练）")
    ap.add_argument("--bkd-lam", type=float, default=1.0)
    ap.add_argument("--bkd-topk", type=int, default=24)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text("utf-8"))
    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = ROOT / data_yaml
    if not data_yaml.exists():
        raise RuntimeError(f"未找到数据配置 {data_yaml}，请先执行 P0-1 数据转换")

    if args.fraction < 1.0:
        data_yaml = build_subset(data_yaml.parent, args.fraction, args.seed) / "data.yaml"

    epochs = args.epochs if args.epochs is not None else cfg["train"]["epochs"]
    batch = args.batch if args.batch is not None else cfg["train"]["batch_size"]
    imgsz = args.imgsz if args.imgsz is not None else cfg["data"]["short_side"]
    lr0 = args.lr if args.lr is not None else cfg["train"]["lr"]
    patience = args.patience if args.patience is not None else cfg["train"]["early_stop_patience"]
    name = args.name or f"{args.model}_f{args.fraction:.2f}_s{args.seed}"

    from ultralytics import YOLO
    model = YOLO(f"{args.model}.pt")
    innovations = {"dat": None, "ltc": None, "bkd": None}

    # ---- I4 LTC：注入有效样本数类别权重 ----
    if args.ltc:
        from innovations.ltc import count_train_instances, install_ltc_loss
        data_cfg = yaml.safe_load(data_yaml.read_text("utf-8"))
        counts = count_train_instances(data_yaml.parent, len(data_cfg["names"]))
        innovations["ltc"] = install_ltc_loss(
            model, counts, beta=args.ltc_beta, max_weight=args.ltc_max_weight
        )
        print("[LTC] 类别权重:", innovations["ltc"]["class_weights"])

    # ---- I2 DAT：注入课程退化增广 ----
    dat_state = None
    if args.dat:
        from innovations.dat import DATState, install_dat
        deg_list = args.dat_degradations.split(",") if args.dat_degradations else None
        dat_state = DATState(
            mode=args.dat_mode, p=args.dat_p, fixed_level=args.dat_fixed_level,
            seed=args.seed, epochs=epochs, degradations=deg_list,
        )
        install_dat(dat_state)
        innovations["dat"] = dat_state.describe()
        print("[DAT] 课程增广已挂载:", innovations["dat"])

    # ---- I3 BKD：注入边界蒸馏 ----
    if args.bkd:
        if not args.bkd_teacher:
            raise ValueError("启用 --bkd 必须提供 --bkd-teacher 权重路径")
        from innovations.bkd import install_bkd_loss
        data_cfg = yaml.safe_load(data_yaml.read_text("utf-8"))
        num_classes = len(data_cfg["names"])
        teacher = YOLO(args.bkd_teacher).model
        teacher.to(args.device if args.device != "cpu" else "cpu")
        if teacher.model[-1].nc != num_classes:
            raise ValueError(
                f"教师类别数 {teacher.model[-1].nc} 与数据集类别数 {num_classes} 不一致，"
                "教师必须是在同一 DocLayNet 类别体系上训练的模型"
            )
        install_bkd_loss(model, teacher, lam=args.bkd_lam, topk=args.bkd_topk)
        innovations["bkd"] = {
            "teacher": args.bkd_teacher, "lam": args.bkd_lam, "topk": args.bkd_topk,
        }
        print("[BKD] 边界蒸馏已挂载:", innovations["bkd"])

    if dat_state is not None:
        def _on_epoch_start(trainer):
            dat_state.set_epoch(trainer.epoch)
        model.add_callback("on_train_epoch_start", _on_epoch_start)

    if args.bkd:
        def _on_train_start(trainer):
            trainer.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "bkd_loss")
        model.add_callback("on_train_start", _on_train_start)

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=args.device,
        seed=args.seed,
        amp=cfg["global"]["amp"],
        workers=cfg["global"]["workers"],
        project=str(OUT / "runs"),
        name=name,
        exist_ok=True,
        val=True,
        optimizer="AdamW",
        lr0=lr0,
        weight_decay=cfg["train"]["weight_decay"],
        warmup_epochs=cfg["train"]["warmup_epochs"],
        warmup_bias_lr=lr0,   # 覆盖 ultralytics 默认 0.1，避免 AdamW 下 pg0 出现 0.05 尖峰
        cos_lr=True,
        patience=patience,
        # 文档版面：禁止水平/垂直翻转（破坏阅读方向）
        fliplr=0.0,
        flipud=0.0,
        verbose=False,
    )

    t0 = time.time()
    results = model.train(**train_kwargs)
    elapsed = round(time.time() - t0, 1)

    if dat_state is not None:
        innovations["dat"] = dat_state.describe()

    run_dir = OUT / "runs" / name
    args_path = run_dir / "train_args.json"
    args_path.write_text(json.dumps({
        "cli": vars(args), "resolved": train_kwargs,
        "elapsed_seconds": elapsed,
        "protocol_source": "configs/base.yaml",
        "fraction": args.fraction,
        "is_smoke": args.fraction < 1.0 or epochs <= 3,
        "innovations": innovations,
    }, ensure_ascii=False, indent=2), "utf-8")

    record = {
        "model": args.model, "epochs": epochs, "batch": batch, "imgsz": imgsz,
        "lr0": lr0, "seed": args.seed, "fraction": args.fraction,
        "train_seconds": elapsed, "status": "ok", "run_dir": str(run_dir),
        "innovations": {k: v for k, v in innovations.items() if v is not None},
        "metrics": {},
    }
    try:
        if results.box is not None:
            record["metrics"]["box_mAP50"] = float(results.box.map50)
            record["metrics"]["box_mAP50_95"] = float(results.box.map)
        if results.seg is not None:
            record["metrics"]["seg_mAP50"] = float(results.seg.map50)
            record["metrics"]["seg_mAP50_95"] = float(results.seg.map)
    except Exception as e:
        record["metrics_note"] = f"指标提取失败: {e}"

    metrics_dir = OUT / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / f"yolo_{name}.json"
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), "utf-8")
    print(f"[done] {elapsed}s -> {out_path}")
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
