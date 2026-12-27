# 数据目录说明

## 来源与许可

本项目使用公开 **LiTS (Liver Tumor Segmentation Benchmark)** 的 131 例带标注训练数据。
数据通过 Medical Segmentation Decathlon (MSD) Task03_Liver 官方 S3 镜像按需提取：

- 官方地址：https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar
- 挑战赛主页：https://competitions.codalab.org/competitions/17094
- 数据集论文：Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis 84:102680, 2023
- MSD 论文：Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 13:4128, 2022
- 许可：CC BY-SA 4.0（以 MSD `dataset.json` 为准）

MSD Task03_Liver 与 LiTS 131 例训练集为同一批病例；70 例测试影像无公开标签，本项目不将其用于指标计算。

## 目录结构

```
raw/
  imagesTr/liver_XXX.nii.gz     # 原始 CT（131 例）
  labelsTr/liver_XXX.nii.gz     # 标注：0 背景，1 肝脏，2 肿瘤
processed/
  liver_XXX_images.npy          # ROI 裁剪 + 256x256 重采样后的 int16 CT 切片 (Z,256,256)
  liver_XXX_labels.npy          # 对应 uint8 标签 (Z,256,256)
  liver_XXX.json                # 空间信息、ROI 框、体素间距、体积统计
  summary.json                  # 全部病例汇总
splits/
  split.json                    # 固定种子患者级 70/15/15 划分
  msd_tar_index.json            # S3 tar 成员索引（偏移/大小）
```

## 获取与预处理命令

实际下载采用 hf-mirror 镜像的 HTTP Range 按需流式提取（仅 imagesTr + labelsTr，262 个文件，约 18.37 GiB），
支持断点续传与失败重试；推荐以循环脚本包裹以自动续传直至完整：

```bash
python scripts/fetch_lits_s3.py --index-only     # 生成 tar 成员索引
python scripts/download_loop.py                 # 循环续传，直至 262/262 完整
python scripts/prepare_data.py                  # NIfTI -> ROI 裁剪 + 256x256 重采样
python scripts/create_split.py                  # 固定种子患者级 70/15/15 划分
```

镜像地址（定义在 `scripts/fetch_lits_s3.py` 的 `URL` 常量）：
`https://hf-mirror.com/datasets/AIBM/Medical_Segmentation_Decathlon/resolve/main/Task03_Liver.tar`
（与 MSD 官方 `Task03_Liver.tar` 内容一致，用于国内稳定下载；如需从官方 S3 获取，将 `URL` 改为官方地址即可。）

## ROI 说明

预处理使用真实肝脏标签外接框并外扩 20 体素进行 ROI 裁剪（`roi_mode: gt_liver`），
这是 LiTS 文献中常用的预处理方式，但属于**使用真实肝脏位置信息的上界设定**；
在真实临床部署中需要额外的肝脏定位/分割模块，本论文将此列为局限与未来工作。
每个病例均保存原始 shape、affine、体素间距与 ROI 框，预测结果可还原至原始 CT 空间。
