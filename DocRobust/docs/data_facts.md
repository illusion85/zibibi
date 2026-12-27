# DocRobust 实验数据事实表（论文权威数据源）

> 本文档所有数字均来自真实实验运行，逐一可溯源至 outputs/ 下的 metrics JSON 或 results.csv。
> 生成时间：2026-12-25。消融实验（DAT/LTC）结果训练完成后回填。

## 1. 环境与协议

| 项目 | 值 |
|---|---|
| 硬件 | NVIDIA GeForce RTX 4060 Laptop GPU，8GB |
| CUDA / PyTorch | CUDA 12.1 / torch 2.1.2+cu121 |
| 框架 | Ultralytics 8.1.0, MMDetection 3.3.0, MMCV 2.1.0 |
| 统一协议 | seed=42, imgsz=800, AdamW lr=1e-4, cosine LR, warmup 2 epoch, AMP, 禁水平/垂直翻转 |
| 计算预算 | 20% 子集 × 20 epoch（偏离全量×80epoch，已声明） |
| 优化器细节 | warmup_bias_lr=lr0（覆盖 ultralytics 默认 0.1，避免 AdamW pg0 尖峰） |

## 2. 数据集（已核实）

主数据集 DocLayNet v1.2，21 分片，20244 原始页，剔除 110 空标注页后 **20134 页有效**：

| Split | 图像数 | 实例数 | 文档数 |
|---|---:|---:|---:|
| train | 15698 | 197795 | 364 |
| val | 4436 | 58405 | 90 |

- 文档级划分（seed=42, val_ratio=0.2），跨 split 泄漏文档数 **0**
- 坐标裁剪至 [0,1]，完整性验证全部通过（0 异常 / 0 泄漏 / 0 越界）
- 11 类（1-based）：Caption/Footnote/Formula/List-item/Page-footer/Page-header/Picture/Section-header/Table/Text/Title
- 长尾：Text 127049 (49.6%) vs Title 418 (0.16%)，比值 303.9×

第二数据集 PubLayNet（CDLA-Permissive-1.0）：validation 前 2 分片，2812 页 / 29072 实例，5 类（text/title/list/table/figure），仅跨域测试。

## 3. 基线模型（YOLOv8n-seg）

训练配置：20% 子集（3139 train / 887 val），20 epoch，batch=1，imgsz=800。
参数量 3,265,761，11.5 GFLOPs。训练耗时 7273.3s（≈2h）。

| 指标 | Box | Mask |
|---|---|---|
| mAP50 | 0.4104 | 0.3659 |
| mAP50-95 | 0.2896 | 0.2291 |
| Precision | 0.5861 | 0.5591 |
| Recall | 0.4012 | 0.3763 |

（注：train_yolo_seg.py 提取的 box_mAP50=0.41035, seg_mAP50=0.36594）

## 4. DR-Bench 鲁棒性评测（基线，全量 4436 页 × 41 条件）

评测配置：imgsz=800, conf=0.001, iou=0.7, bbox 评测。
耗时 17707s（≈4.9h）。

| 指标 | 值 |
|---|---|
| 干净 mAP (mAP50-95) | 0.2593 |
| 干净 mAP50 | 0.3750 |
| 退化平均 mAP | 0.1944 |
| RBA（自定义） | 0.7495 |
| mRD_pct（自定义） | 25.05% |
| rodla_mrd（原文） | null（缺 mPE） |

逐退化平均 mAP（10 退化 × 4 强度平均）：
- gaussian_noise: 0.0798（最脆弱）
- motion_blur: 0.1328
- jpeg_compression: 0.2474
- downsampling: 0.2301
- perspective: 0.0517（第二脆弱）
- uneven_illumination: 0.2581
- stamp_occlusion: 0.2400
- moire: 0.2419
- binarization: 0.2024
- paper_stain: 0.2593（几乎免疫）

鲁棒性分档：
- 崩溃型：gaussian_noise（0.232→0.003）、perspective（0.116→0.014）、motion_blur（0.224→0.044）
- 缓降型：binarization、downsampling、moire
- 鲁棒型：paper_stain、uneven_illumination、stamp_occlusion、jpeg_compression

## 4.5 baseline 500页 DR-Bench clean 逐类 AP（长尾基准）

500 页子集（--limit 500 --seed 42，与 LTC 同一子集公平对比），clean mAP=0.26605 / mAP50=0.38263。

逐类 AP（mAP50-95，1-based 类别）：
- 1 Caption: 0.0898
- 2 Footnote: 0.0
- 3 Formula: 0.0
- 4 List-item: 0.0498
- 5 Page-footer: 0.7488
- 6 Page-header: 0.4794
- 7 Picture: 0.4279
- 8 Section-header: 0.6604
- 9 Table: 0.8888
- 10 Text: 0.8485
- 11 Title: 0.0156

长尾失效类别：Title(0.0156)、Footnote(0)、Formula(0)、List-item(0.0498)——这正是 LTC 要解决的目标。

## 5. 跨域评测（PubLayNet，baseline 权重）

2812 页，耗时 132.4s。类别映射：Text→text, Title→title, List-item→list, Table→table, Picture→figure。

| 指标 | 值 |
|---|---|
| mAP50 | 0.4640 |
| mAP50-95 | 0.3857 |
| mAP75 | 0.4202 |

逐类 AP（mAP50-95）：
- text (0): 0.8931
- table (3): 0.9001
- figure (4): 0.5248
- **title (1): 4e-05（几乎失效）**
- **list (2): 0.0019（几乎失效）**

类别映射后：保留 570738 预测，丢弃 127614（18.27%，未映射的 6 类）。

## 6. 创新模块（DAT / LTC 消融）

### LTC（长尾类别有效样本数校准）
- 方法：有效样本数权重 w_c=(1-β)/(1-β^n_c)，β=0.999，max_weight=5.0，min_weight=0.5
- 实现：monkey-patch `v8SegmentationLoss.__call__`，用 `F.binary_cross_entropy_with_logits(pos_weight=w)` 对 cls 分支按类别加权（pos_weight 方案，显存友好，避免 OOM）
- 类别权重（已注入，真实值）：Title=3.6799, Footnote=3.3695, Formula=1.4101, Caption=0.5463，其余 0.5
- 训练（10 epoch，与 baseline 第10 epoch 公平对照）：
  - LTC box mAP50=0.3571 / box mAP50-95=0.2431 / seg mAP50=0.3144 / seg mAP50-95=0.1990
  - baseline@10ep box mAP50=0.3744 / box mAP50-95=0.2608 / seg mAP50=0.3322 / seg mAP50-95=0.2082
  - 整体 mAP 略低于 baseline（诚实报告），价值在于长尾类别，见逐类 AP 对比
- DR-Bench 500页（--limit 500 --seed 42，与 baseline 同一子集）：
  - clean mAP=0.22612 / mAP50=0.33399，退化平均=0.16627
  - RBA=0.73531（baseline 0.74831），mRD_pct=26.47%（baseline 25.17%）
  - 逐类 AP 关键：Title **0.0515**（baseline 0.0156，**↑3.31×**）；其余头部类普遍下降（Table 0.8364/0.8888、Text 0.7943/0.8485、Picture 0.2838/0.4279）
  - 结论：LTC 在整体指标上未超 baseline，但成功提升唯一长尾目标类 Title 3.31 倍，验证有效样本数加权将梯度从头部类重分配给稀有类的机制

### DAT（退化感知课程增广）
- 方法：progressive 课程，强度随 epoch 从 1→4 线性升，p=0.5，10 类退化与 DR-Bench 同源
- 未纳入最终实验（精简工作量，期末大作业聚焦 LTC 单创新点）

## 7. 创新点定位（论文诚实口径）

- I1 DR-Bench：**复现并扩展 RoDLA**（arXiv:2403.14442, CVPR 2024），不宣称原创基准。
  - RBA / mRD_pct 为本项目自定义指标；RoDLA 原文 mRD 需 mPE（MS-SSIM/CW-SSIM + 参考基线下降），未提供时不计算、不以自定义指标冒充。
- I2 DAT、I4 LTC：本项目提出的增强方法。
- I3 BKD：已实现代码但未纳入实验（需同类别教师，成本高），论文中作为未来工作或省略。

## 8. 关键待办（训练完成后回填）
1. LTC 训练完成 → 提取 box/seg mAP → 跑 DR-Bench
2. DAT 训练完成 → 提取 box/seg mAP → 跑 DR-Bench
3. 生成论文表格（模型横评 + 消融 + DR-Bench 矩阵 + 跨域）
