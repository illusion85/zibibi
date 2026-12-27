#!/usr/bin/env bash
# DocRobust mini 复现路径（真实脚本，禁止估算指标）
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python}"

echo "=== [1/4] 数据准备：parquet -> COCO + 坐标修复 ==="
"$PY" scripts/prepare_data.py --dataset doclaynet --train-shards 21 --seed 42 \
    --out-dir outputs/data_v2/coco

echo "=== [2/4] COCO -> YOLO 分割格式 + 完整性验证 ==="
"$PY" scripts/coco_to_yolo.py --coco-dir outputs/data_v2/coco --out-dir outputs/data_v2/yolo
"$PY" scripts/verify_dataset.py --data-dir outputs/data_v2

echo "=== [3/4] 5% 子集 smoke test（仅验证工程链路，非正式结论） ==="
"$PY" scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.05 --epochs 2 \
    --batch 1 --imgsz 800 --seed 42 --name smoke05

echo "=== [4/4] DR-Bench 链路验证（12 页 × 2 退化 × 2 强度） ==="
"$PY" scripts/run_drbench.py --weights outputs/runs/smoke05/weights/best.pt \
    --limit 12 --degradations gaussian_noise,jpeg_compression --levels 1,4 --tag smoke_check

echo "=== DONE ==="
