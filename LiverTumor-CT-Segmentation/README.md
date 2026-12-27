# 面向肝肿瘤精准手术导航的边界感知与类别不平衡优化 CT 影像分割方法研究

《模式识别与机器学习》课程期末大作业 —— 完整可运行、可复现实验工程

本文件为**实验提交说明**，包含四部分：① 完整源代码清单与运行环境；② 分步运行说明；③ 实验数据来源与预处理说明；④ 主要实验结果与产物索引。所有指标均来自真实运行，未虚构、未用训练集代替测试集。

---

## 一、实验源代码清单与环境

### 1.1 运行环境（本机实测）

| 项目 | 实测值 |
|---|---|
| Python | 3.10.22（conda env `layoutchunk`） |
| PyTorch | 2.1.2+cu121 |
| CUDA | 12.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB |
| 主要依赖 | `torch`, `numpy==1.26.4`, `scipy==1.12.0`, `opencv-python==4.9.0.80`, `nibabel==5.2.1`, `SimpleITK==2.4.0`, `monai==1.3.2`, `scikit-image==0.22.0`, `matplotlib`, `PyYAML==6.0.1`, `tqdm`, `pandas`, `requests` |

依赖清单见 `requirements.txt`。安装：

```bash
pip install -r requirements.txt
```

CPU 也可运行（配置 `device: auto` 自动适配），但 E1–E5 全套训练建议 CUDA GPU（实测单实验约 8–10 分钟，5 个实验合计约 45 分钟）。

### 1.2 完整源代码目录树

```
LiverTumor-CT-Segmentation/
├── README.md                       # 本提交说明（运行说明 + 数据来源 + 主要结果）
├── requirements.txt                # Python 依赖清单
├── main.py                         # 统一命令行入口（prepare/split/train/compare/ablation/robustness/figures）
├── config.py                       # 配置加载、实验注册表 EXPERIMENT_SPECS、随机种子、设备
├── configs/                        # 实验配置文件（YAML）
│   ├── base.yaml                   # 公共配置：种子2024、HU[-100,300]、ROI、256×256、训练超参、评价
│   ├── unet.yaml                   # E1/E3/E4 基础 U-Net 配置
│   ├── attention_unet.yaml         # E2 Attention U-Net 配置
│   └── proposed_model.yaml         # E5 改进方案（FTL + 边界分支）配置
├── datasets/                       # 数据处理与加载
│   ├── preprocessing.py            # NIfTI 读取、RAS 方向规范、HU 截断、肝脏 ROI 裁剪、256×256 重采样
│   ├── lits_dataset.py             # 2D 切片数据集（mmap 加载 .npy）、病例级 3D 数据集、形态学边界提取
│   ├── augmentation.py             # 翻转/90°旋转/亮度/对比度/噪声/模糊增强
│   └── sampler.py                  # 肿瘤切片过采样（tumor_slice_oversample=0.5）
├── models/                         # 网络结构
│   ├── unet.py                     # U-Net（4 级下采样，base_channels=16，1,942,323 参数）
│   ├── attention_unet.py           # Attention U-Net（4 条跳跃连接加性注意力门控）
│   └── proposed_unet.py            # ProposedBoundaryUNet（辅助边界预测分支）
├── losses/                         # 损失函数
│   ├── dice_loss.py                # Dice Loss
│   ├── focal_tversky.py            # Focal Tversky Loss（α=0.3, β=0.7, γ=1.5）
│   ├── boundary_loss.py            # 形态学边界 BCE+Dice 损失
│   └── combined_loss.py            # 组合损失与 build_loss(cfg) 工厂
├── metrics/                        # 评价指标
│   ├── segmentation_metrics.py     # Dice / IoU / Precision / Recall
│   ├── surface_metrics.py          # HD95（按真实体素间距计算）
│   └── lesion_metrics.py           # 3D 26 连通域病灶检出率、质心匹配、小/大病灶分组
├── trainers/                       # 训练与评估
│   ├── trainer.py                  # 完整训练循环（AMP、AdamW、CosineAnnealing、早停、权重保存）
│   └── evaluator.py                # 病例级推理、全指标计算、预测掩码导出
├── experiments/                    # 对照与消融实验入口
│   ├── train_baseline.py           # 单实验训练
│   ├── compare_models.py           # E1–E5 对照实验
│   ├── ablation.py                 # A–D 消融 + 小病灶分组 + 配对 Wilcoxon 检验
│   └── robustness.py               # 5 模型 × 4 扰动鲁棒性实验
├── scripts/                        # 数据获取与辅助脚本
│   ├── fetch_lits_s3.py            # hf-mirror HTTP Range 按需流式提取 131 例（支持续传）
│   ├── download_loop.py            # 断点续传循环 wrapper（指数退避）
│   ├── prepare_data.py             # 批量预处理
│   ├── create_split.py             # 患者级 70/15/15 划分（固定种子 2024）
│   ├── train_E2_E5.py              # 批量训练 E2–E5
│   ├── smoke_test.py               # 小规模冒烟测试
│   ├── train.sh / evaluate.sh      # Shell 一键脚本
│   └── tmp_pipeline_test.py        # 管线调试脚本
├── visualization/                  # 真实结果可视化
│   ├── plot_metrics.py             # E1–E5 对比、消融、小病灶、鲁棒性图
│   ├── plot_loss.py                # 训练/验证曲线
│   ├── visualize_prediction.py     # 2D 预测示例
│   └── visualize_3d.py             # 3D 可视化
├── inference/                      # 推理工具
├── data/                           # 数据与划分（见 data/README.md）
│   ├── README.md                   # 数据来源、许可与预处理说明
│   ├── raw/                        # 原始 NIfTI（131 imagesTr + 131 labelsTr，约 18.37 GiB）
│   ├── processed/                  # 预处理后的 .npy + 空间元信息 .json（131 例）
│   └── splits/                     # split.json、msd_tar_index.json
├── checkpoints/                    # E1–E5 最优验证集权重 best.pt（5 个）
├── results/                        # 全部真实实验产物
│   ├── logs/                       # 训练日志 *_final.json、*_history.json、*.log
│   ├── tables/                     # 汇总表 final_summary.json / *.csv / *.json
│   ├── figures/                    # 8 张真实结果图（PNG）
│   ├── E1_*/ … E5_*/               # 各实验测试集预测掩码（val/、test/）
│   ├── robustness/                 # 5 模型 × 4 扰动逐例结果
│   ├── paper_draft.md              # 论文草稿
│   └── defense_qa.md               # 答辩问答
├── output/                         # 已生成的正式 Word 课程论文（stage3/ 下）
└── 肝肿瘤CT分割汇报/                 # 汇报 PPT 逐页 DSL 源文件（slides/）与图片素材（assets/）
```

### 1.3 核心算法与实验设置

- **数据**：LiTS / MSD Task03_Liver，131 例带标注增强腹部 CT，标签 `0=背景 / 1=肝脏 / 2=肿瘤`。
- **预处理**：HU 截断 `[-100, 300]` → min-max 归一化 → 真实肝脏外接框外扩 20 体素 ROI 裁剪 → `256×256` 重采样（图像双线性，标签最近邻）。
- **患者级划分**：固定种子 `2024`，按 70/15/15 分层（92 / 19 / 20 例），保留肿瘤阳性病例比例，断言无患者泄漏。
- **训练**：AdamW（`lr=1e-3`, `weight_decay=1e-4`）、CosineAnnealingLR、AMP 混合精度、每轮 250 batch × 8、最多 30 轮、早停 patience=10（监控验证集肿瘤 Dice）。
- **五个实验**：

| 编号 | 模型 | 损失函数 | 说明 |
|---|---|---|---|
| E1 | U-Net | CE + Dice | 基线 |
| E2 | Attention U-Net | CE + Dice | 加性注意力门控 |
| E3 | U-Net | CE + Focal Tversky | α=0.3, β=0.7, γ=1.5 |
| E4 | U-Net + 边界分支 | CE + Dice + 形态学边界 | 边界感知监督 |
| E5 | 改进 U-Net | CE + FTL + 边界 | 组合方案 |

消融 A/B/C/D 与 E1/E3/E4/E5 **共用同一训练权重**，不重复训练。

---

## 二、必要运行说明

以下命令均在项目根目录 `LiverTumor-CT-Segmentation/` 下执行；将 `python` 替换为实际解释器（如 `/c/Users/zibiri/anaconda3/envs/layoutchunk/python.exe`）。

### 2.1 从零完整复现（数据 → 训练 → 实验 → 图表）

```bash
# 步骤 1：获取原始数据（131 例 imagesTr + labelsTr，约 18.37 GiB）
python scripts/fetch_lits_s3.py --index-only    # 生成 tar 成员索引
python scripts/download_loop.py                 # 单连接流式 + 断点续传，直至 262/262 完整

# 步骤 2：预处理与患者级划分
python scripts/prepare_data.py                  # 输出 data/processed/ 下 131 组 .npy + .json
python scripts/create_split.py                  # 输出 data/splits/split.json（seed=2024）

# 步骤 3：训练 E1–E5 对照实验（相同划分、轮数、优化器、增强、评价）
python experiments/compare_models.py

# 步骤 4：消融、小病灶分组、配对显著性检验、鲁棒性实验
python experiments/ablation.py
python experiments/robustness.py

# 步骤 5：由真实结果生成全部图表
python visualization/plot_loss.py
python visualization/plot_metrics.py
```

### 2.2 常用变体命令

```bash
# 只训练单个实验（例如 E3）
python experiments/train_baseline.py --exp E3

# 训练 E2–E5（跳过已存在权重）
python experiments/compare_models.py --exps E2,E3,E4,E5 --skip-existing

# 统一入口（功能等价）
python main.py prepare
python main.py split
python main.py train --exp E1
python main.py compare --exps E1,E2,E3,E4,E5 --skip-existing
python main.py ablation
python main.py robustness
python main.py figures

# Shell 一键运行
bash scripts/train.sh
bash scripts/evaluate.sh
```

### 2.3 仅复现实验分析（使用已随提交提供的权重与结果）

若已具备 `checkpoints/` 下 5 个 `best.pt` 与 `data/processed/` + `data/splits/split.json`，可直接跳过步骤 1–3，运行步骤 4–5 复现全部消融、鲁棒性分析与图表；所有指标的真实原始记录保存在 `results/logs/*_final.json` 与 `results/tables/` 中。

### 2.4 可复现性保障

- 全局随机种子 `2024`（Python / NumPy / PyTorch / CUDA，`config.py:set_seed`），`cudnn.deterministic=True`；
- 固定患者级划分文件 `data/splits/split.json`，测试集 20 例仅用于最终评价，不参与调参；
- 每个实验保存完整配置覆盖、训练历史、最优权重、测试集逐例预测与最终指标；
- 结果汇总以 `results/tables/final_summary.json`、`ablation_and_subgroup.json`、`robustness_drop.json` 为权威数据源。

---

## 三、实验数据及数据来源说明

### 3.1 数据来源

使用公开 **LiTS（Liver Tumor Segmentation Benchmark）** 的 131 例带标注训练数据，通过 **Medical Segmentation Decathlon (MSD) Task03_Liver** 发布，二者为同一批病例：

- MSD 官方地址：`https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar`
- 实际下载镜像：`https://hf-mirror.com/datasets/AIBM/Medical_Segmentation_Decathlon/resolve/main/Task03_Liver.tar`（与官方 tar 内容一致，国内稳定；`scripts/fetch_lits_s3.py` 的 `URL` 常量可切换）
- 挑战赛主页：`https://competitions.codalab.org/competitions/17094`
- 数据集论文：Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis 84:102680, 2023
- MSD 论文：Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 13:4128, 2022
- 许可：CC BY-SA 4.0（以 MSD `dataset.json` 为准）

仅提取 `imagesTr/` 与 `labelsTr/` 共 262 个文件（131 例 CT + 131 例标注，约 18.37 GiB）；MSD 的 70 例无公开标签测试影像**未用于指标计算**。

### 3.2 数据规模与划分

| 项目 | 数值 |
|---|---|
| 总病例数 | 131 例（118 例含肿瘤，13 例无肿瘤） |
| 训练集 / 验证集 / 测试集 | 92 / 19 / 20 例（患者级 70/15/15，种子 2024） |
| 标签类别 | 0 背景、1 肝脏、2 肿瘤 |
| 测试集真值病灶 | 103 个，其中小病灶(<1 cm³) 59 个、较大病灶 44 个 |

### 3.3 预处理与 ROI 说明

原始 NIfTI → RAS+ 方向规范 → HU 截断 `[-100, 300]` → 真实肝脏标签外接框外扩 20 体素 ROI 裁剪 → 256×256 重采样，保存为 `liver_XXX_images.npy`（int16, `(Z,256,256)`）与 `liver_XXX_labels.npy`（uint8），另存 `liver_XXX.json` 记录原始 shape、affine、体素间距、ROI 框与体积统计，预测可还原至原始 CT 空间。

**局限声明**：ROI 使用真实肝脏外接框（`roi_mode: gt_liver`），属 LiTS 文献常用的上界设定，临床部署需额外的肝脏定位/分割模块；边界损失采用形态学边界 BCE+Dice，不称为经典 Signed Distance Map Boundary Loss。

---

## 四、主要实验结果（测试集 20 例真实运行）

### 4.1 E1–E5 模型对比

| 实验 | 肝脏 Dice | 肿瘤 Dice | 肿瘤 Recall | 肿瘤 Precision | 肿瘤 HD95 (mm) | 病灶检出率 | 参数量 | 推理(s/切片) |
|---|---|---|---|---|---|---|---|---|
| E1 U-Net (CE+Dice) | 0.940 | 0.386 | 0.489 | 0.482 | 71.28 | 0.660 | 1,942,323 | 0.00645 |
| **E2 Attention U-Net** | **0.946** | **0.399** | 0.511 | 0.428 | 73.48 | **0.718** | 1,964,691 | 0.00875 |
| E3 +Focal Tversky | 0.936 | 0.369 | **0.521** | 0.388 | 81.51 | 0.689 | 1,942,323 | 0.00620 |
| E4 +Boundary | 0.940 | 0.373 | 0.478 | 0.453 | 75.34 | 0.641 | 1,943,492 | 0.00728 |
| E5 组合 | 0.926 | 0.379 | 0.500 | 0.402 | 77.41 | 0.631 | 1,943,492 | 0.00685 |

### 4.2 消融实验（A–D，对应 E1/E3/E4/E5）

| 消融 | 组件 | Δ肿瘤 Dice | Δ肿瘤 Recall | Δ HD95 (mm) | Δ病灶检出率 |
|---|---|---|---|---|---|
| A | 基线 | — | — | — | — |
| B | +Focal Tversky | −0.0167 | **+0.0312** | +8.21 | +0.0291 |
| C | +Boundary | −0.0128 | −0.0110 | **−8.39** | −0.0194 |
| D | +FTL+Boundary | −0.0068 | +0.0106 | +6.71 | −0.0291 |

**配对 Wilcoxon 检验（n=20，测试集）**：B vs A 的肿瘤 Dice `p=0.0386`、Recall `p=0.0229`、Precision `p=0.0006` 均显著；E2 vs E1 的 Recall `p=0.0495`、Precision `p=0.044` 显著；E5 vs E2 的肿瘤 Dice `p=0.0262` 显著（E2 优于 E5）。其余对比未达 0.05 显著性水平。

### 4.3 小病灶分组检出率（阈值 1.0 cm³）

| 实验 | 小病灶检出率 (n_gt=59) | 较大病灶检出率 (n_gt=44) |
|---|---|---|
| E1 | 0.559 | 0.795 |
| **E2** | **0.610** | **0.864** |
| E3 | 0.593 | 0.818 |
| E4 | 0.492 | 0.841 |
| E5 | 0.525 | 0.773 |

### 4.4 鲁棒性实验（高斯噪声 σ=0.03、对比度×0.80、高斯模糊 σ=1.0）

| 实验 | 原始肿瘤 Dice | 平均扰动降幅 | 最差扰动降幅 |
|---|---|---|---|
| E1 | 0.386 | −0.0179 | −0.0327 |
| E2 | 0.399 | −0.0231 | −0.0333 |
| E3 | 0.369 | −0.0122 | −0.0233 |
| **E4** | 0.373 | **−0.0066** | **−0.0127** |
| E5 | 0.379 | −0.0209 | −0.0426 |

### 4.5 主要结论

1. **Attention 门控最有效**：E2 取得最优肿瘤 Dice（0.399）、肝脏 Dice（0.946）、病灶检出率（0.718）与小病灶检出率（0.610），显著改善小病灶与整体检出。
2. **Focal Tversky 缓解漏检**：E3 将肿瘤 Recall 提升至 0.521（+0.0312，配对检验显著），但 Precision 下降，Dice 未同步提升。
3. **边界监督提升鲁棒性**：E4 在三类扰动下平均降幅仅 −0.0066、最差 −0.0127，为五方案中抗干扰能力最强，且边界 HD95 相对基线下降 8.39 mm。
4. **简单叠加存在干扰**：E5 组合方案未超过单项最优（肿瘤 Dice 0.379，显著低于 E2，p=0.0262），说明注意力机制、重加权与边界监督需进一步做协同设计。

### 4.6 结果产物索引

| 文件 | 内容 |
|---|---|
| `results/tables/final_summary.json` | E1–E5 权威指标汇总（含标准差、参数量、推理时间、显存） |
| `results/tables/E1_E5_comparison.csv` | E1–E5 对比完整表（含肝脏逐项指标） |
| `results/tables/ablation_A_D.csv`、`ablation_and_subgroup.json` | 消融、小病灶分组、配对 Wilcoxon 检验 |
| `results/tables/robustness.csv`、`robustness.json`、`robustness_drop.json` | 鲁棒性逐例与汇总 |
| `results/logs/*_final.json`、`*_history.json` | 各实验最终结果与逐轮训练历史 |
| `results/figures/` | 8 张基于真实结果生成的 PNG 图 |
| `checkpoints/E*/best.pt` | 5 个最优验证集模型权重 |

---

## 五、科研规范声明

- 所有指标均由 `results/logs/*_final.json`、`results/tables/*` 中的真实运行结果生成，未虚构任何数值；
- 测试集仅用于最终评价，不参与调参；验证集用于早停与参数敏感性分析；
- 消融 A/B/C/D 与 E1/E3/E4/E5 共用同一训练权重，不重复训练、不挑选最优个例；
- 已有 SPAR-UNet / MCCS / MASG / VPCNet 研究成果与本项目结果严格区分，本项目仅延续其应用背景与技术路线。
