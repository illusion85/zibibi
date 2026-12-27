# DocRobust P1-1 模型方案与兼容性记录

## 5 个候选模型（对齐总控优先清单）

| # | 模型 | 分支 / 框架 | 权重 | 配置 | 任务类型 |
|---|---|---|---|---|---|
| 1 | YOLOv8n-seg | Ultralytics 8.1.0 | `yolov8n-seg.pt`（7.05MB，已验证 torch.load） | `scripts/train_yolo_seg.py` | 检测 + 实例分割 |
| 2 | YOLOv8s-seg | Ultralytics 8.1.0 | `yolov8s-seg.pt`（23.9MB，已验证 torch.load） | `scripts/train_yolo_seg.py` | 检测 + 实例分割 |
| 3 | Faster R-CNN (R50-FPN) | MMDetection 3.3.0 | `weights/faster_rcnn_r50_fpn_1x_coco.pth`（167MB，已下载） | `configs/mmdet/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py` | 目标检测 |
| 4 | Mask R-CNN (R50-FPN) | MMDetection 3.3.0 | `weights/mask_rcnn_r50_fpn_1x_coco.pth`（177MB，已下载） | `configs/mmdet/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py` | 检测 + 实例分割 |
| 5 | RTMDet-Ins | MMDetection 3.3.0 | 待核（官方权重 URL 需进一步定位） | `configs/mmdet/rtmdet/rtmdet-ins_m_8xb32-300e_coco.py` | 实例分割（备选） |

## 网络可达性与权重获取决策

- GitHub 直连不可达（ReadTimeout）；**gh-proxy.com** 可访问 GitHub release 与 raw.githubusercontent.com
- Ultralytics 官方 seg 权重经 `gh-proxy.com` 下载并验证为有效 `SegmentationModel`
- MMDetection v3.3.0 官方 `docs/en/model_zoo.md` 的权重链接沿用 `download.openmmlab.com/mmdetection/v2.0/...` 路径，Faster R-CNN 与 Mask R-CNN 权重均 HTTP 200 可达；v3.0 路径 404 属路径误解，非权重不可用
- MMDetection v3.3.0 的 12 个 config 文件（含 `_base_` 依赖）经 `scripts/fetch_mmdet_configs.py` 从 gh-proxy 下载至 `configs/mmdet/`，`mmengine.config.Config.fromfile` 全部解析成功

## 数据格式与类别一致性

- Ultralytics 分支：`outputs/data_v2/yolo/`（0-based 类别，分割多边形）
- MMDetection 分支：`outputs/data_v2/coco/`（1-based 类别 ID 1..11）
- DocLayNet 官方 1-based 类别 ID 与 mmdet 原生 COCODataset（0 为背景、1..N 为前景）天然一致，无需重映射
- 两个分支的 20% 子集均按 `seed=42` 抽样，保证同一批训练图像

## 无法完全统一的训练设置（逐条声明）

1. **有效 batch**：`configs/base.yaml` 要求 `batch_size=1, grad_accum=8`（有效 batch=8）；受单卡 8GB 与 ultralytics/mmdet 实现差异限制，实际均为 `batch=1, accumulate=1`，已在 `configs/overrides/compute_budget.yaml` 声明。
2. **数据增广**：Ultralytics 默认 RandomPersist/HSV/Translate/Scale 与 mmdet 的 `RandomFlip/Resize/RandomCrop` 流水线不同；统一关闭翻转与随机裁剪，但其余细节仍有差异，须在实验表中注明。
3. **输入尺寸**：Ultralytics 使用正方形 800×800；mmdet 使用 `(800, 1333)` 保持长宽比。两者短边均为 800，但长边处理不同。
4. **权重兼容性**：mmdet 官方 v3.3.0 configs 加载 v2.0 路径权重的实际参数匹配率须在首次训练时从 mmengine 日志核实并记录，不作为预先结论。

## 评测统一口径

- 所有模型统一使用 `eval/evaluate_coco.py`（pycocotools）在**完整 val 4436 图**上计算 bbox mAP50 / mAP50-95 / 每类 AP
- DR-Bench 鲁棒性评测统一使用 `scripts/run_drbench.py`，固定同一批测试页与同一退化种子
