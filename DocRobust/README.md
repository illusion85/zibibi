# DocRobust

《面向复杂退化与跨域场景的文档版面分析鲁棒性评测及增强方法研究》
研究生计算机视觉课程期末大作业。

以文档版面分析（目标检测 / 实例分割）为主线，研究模型在真实图像退化与跨数据集条件下的鲁棒性，并探索退化感知训练（DAT）、边界知识蒸馏（BKD）、长尾类别校准（LTC）等增强方法。I1（DR-Bench）定位为**复现并扩展 RoDLA**（arXiv:2403.14442, CVPR 2024），不宣称原创基准。

## 目录结构

```
configs/base.yaml          统一实验协议（seed=42, 80 epochs, 文档级划分, patience=10）
configs/overrides/         计算预算偏离声明与 5 模型方案记录
configs/mmdet/             MMDetection v3.3.0 官方 configs（含 _base_ 依赖）
degradations/degrade.py    10 类退化 × 4 强度
degradations/drbench.py    鲁棒性评测（RBA / mRD_pct 自定义；RoDLA 原文 mRD 需 mPE）
innovations/dat.py         I2 退化感知课程增广（progressive / fixed / uniform）
innovations/bkd.py         I3 边界知识蒸馏（边界加权前景概率图）
innovations/ltc.py         I4 长尾类别有效样本数校准
eval/evaluate_coco.py      基于 pycocotools 的真实 COCO mAP 评测
eval/evaluate_cross_domain.py DocLayNet→PubLayNet 显式类别映射跨域评测
scripts/prepare_data.py    parquet → COCO + PNG 导出 + 坐标裁剪与校验
scripts/coco_to_yolo.py    COCO → YOLO 分割格式 + 坐标归一化校验
scripts/verify_dataset.py  独立完整性验证与数据统计报告
scripts/prepare_publaynet.py PubLayNet validation → 5 类 COCO/YOLO 跨域测试集
scripts/train_yolo_seg.py  YOLOv8-seg 训练入口（--fraction + DAT/BKD/LTC 开关）
scripts/train_mmdet.py     MMDetection 训练入口（Faster/Mask R-CNN, RTMDet-Ins）
scripts/run_drbench.py     DR-Bench 端到端评测（干净基线 + 退化矩阵 + 热力图）
scripts/make_report_tables.py 从真实 metrics JSON 生成论文表格（不填充缺失项）
scripts/collect_env.py     硬件 / 依赖版本 / 种子采集
outputs/data_v2/           当前权威数据（COCO、YOLO、日志、统计报告）
outputs/publaynet/         PubLayNet 跨域测试集（2812 页，5 类映射）
archive/                   旧题 LayoutChunk 与旧版数据产物归档（仅留追溯，不参与复现）
```

## 环境

- Python 3.10，PyTorch 2.1.2+cu121，CUDA 可用
- MMCV 2.1.0、MMDetection 3.3.0、Ultralytics 8.1.0、pycocotools、OpenCV 4.9.0
- 硬件：NVIDIA GeForce RTX 4060 Laptop GPU（8GB）
- 真实采集结果见 `outputs/environment.json`

## 数据（已核实）

主数据集 DocLayNet v1.2，21 个完整分片，20244 页原始页面，剔除 110 个空标注页后 **20134 页有效**：

| Split | 图像数 | 实例数 | 文档数 |
|---|---:|---:|---:|
| train | 15698 | 197795 | 364 |
| val | 4436 | 58405 | 90 |

- 类别：官方 1-based 11 类，与 parquet 真值完全一致（类别 ID 1..11）
- 文档级划分（seed=42，val_ratio=0.2），跨 split 泄漏文档数 **0**
- 坐标已裁剪至 `[0,1]`，完整性验证全部通过（详见 `outputs/data_v2/dataset_statistics.md`）
- 长尾分布：Text 127049，Title 418，Footnote 551，Formula 1084

第二数据集 PubLayNet（CDLA-Permissive-1.0）：validation 前 2 分片，2812 页 / 29072 实例，5 类（text/title/list/table/figure），**仅用于跨数据集泛化测试，不做跨域训练**。类别映射见 `scripts/prepare_publaynet.py`：DocLayNet Text→text、Title→title、List-item→list、Table→table、Picture→figure；其余 6 类预测在评测时显式丢弃并记录比例。

## 复现核心链路

```bash
PY=python

# 1. 数据准备（parquet → COCO + YOLO + 完整性验证）
$PY scripts/prepare_data.py --dataset doclaynet --train-shards 21 --seed 42 --out-dir outputs/data_v2/coco
$PY scripts/coco_to_yolo.py --coco-dir outputs/data_v2/coco --out-dir outputs/data_v2/yolo
$PY scripts/verify_dataset.py --data-dir outputs/data_v2

# 2. 5% 子集 smoke test（仅验证工程链路，不得作为正式结论）
$PY scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.05 --epochs 2 --name smoke05

# 3. DR-Bench 鲁棒性评测（示例：12 页 × 2 退化 × 2 强度）
$PY scripts/run_drbench.py --weights outputs/runs/smoke05/weights/best.pt --limit 12 \
    --degradations gaussian_noise,jpeg_compression --levels 1,4 --tag smoke_check

# 4. 创新模块消融（示例：在 20% 子集上启用 DAT / LTC；BKD 需 trained teacher）
$PY scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --dat --name yolov8n_dat
$PY scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --ltc --name yolov8n_ltc

# 5. PubLayNet 跨域评测与真实结果汇总
$PY scripts/prepare_publaynet.py
$PY eval/evaluate_cross_domain.py --weights outputs/runs/yolov8n_base/weights/best.pt --tag yolov8n_base
$PY scripts/make_report_tables.py
```

计算预算偏离（20% 子集 × 20 epoch，而非全量 × 80 epoch）已在 `configs/overrides/compute_budget.yaml` 与 `model_plan.md` 逐条声明。

## 指标定义（禁止混称）

- **RBA**（本项目自定义）= 跨退化平均 mAP / 干净 mAP，越高越鲁棒
- **mRD_pct**（本项目自定义）= (干净 mAP − 跨退化平均 mAP) / 干净 mAP × 100%，越低越鲁棒
- **RoDLA 原文 mRD** = mean(ΔmAP / mPE)，其中 mPE 由 MS-SSIM、CW-SSIM 与参考基线模型的性能下降共同计算，越低越鲁棒；未提供 mPE 时 `rodla_mrd` 返回 `null`，不以 `mRD_pct` 冒充原文指标

## 论文对应的实际复现命令

```bash
PY=python

# Baseline：20% 子集 × 20 epoch
$PY scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 20 --name yolov8n_base

# LTC：10 epoch（pos_weight 有效样本数加权，见 innovations/ltc.py）
$PY scripts/train_yolo_seg.py --model yolov8n-seg --fraction 0.2 --epochs 10 --ltc --name yolov8n_ltc10

# DR-Bench 500 页公平对比（seed=42，41 条件）
$PY scripts/run_drbench.py --weights outputs/runs/yolov8n_base/weights/best.pt --limit 500 --tag yolov8n_base_l500
$PY scripts/run_drbench.py --weights outputs/runs/yolov8n_ltc10/weights/best.pt --limit 500 --tag yolov8n_ltc10_l500

# PubLayNet 跨域评测
$PY eval/evaluate_cross_domain.py --weights outputs/runs/yolov8n_base/weights/best.pt --tag yolov8n_base
```

## 最终实验结果（2026-12-25，全部来自真实运行）

| 实验 | 关键指标 |
|---|---|
| Baseline 训练（20 ep） | box mAP50 = 0.410；seg mAP50 = 0.366 |
| Baseline DR-Bench 全量（4436 页 × 41 条件） | RBA = 0.749；mRD_pct = 25.05% |
| Baseline DR-Bench 500 页 | clean mAP = 0.26605；RBA = 0.74831；mRD_pct = 25.17% |
| LTC 训练（10 ep） | box mAP50 = 0.357；cls_loss 2.02–2.46（加权生效） |
| LTC DR-Bench 500 页 | clean mAP = 0.22612；RBA = 0.73531；mRD_pct = 26.47% |
| PubLayNet 跨域（baseline） | mAP50 = 0.464 |
| **LTC 长尾类别收益** | **Title AP：0.01556 → 0.05154（↑3.31×）** |

诚实结论：LTC 在 10 epoch 欠训练预算下整体 mAP 与 RBA/mRD_pct 略低于 baseline，但成功将梯度从头部类重新分配给稀有类 Title（AP 提升 3.31 倍），验证了有效样本数加权的长尾校准机制。DAT 与 BKD 模块代码保留，未纳入本次课程论文正式消融。

数据事实表与论文执行依据见 `docs/data_facts.md`、`docs/paper_user_query.md`。
