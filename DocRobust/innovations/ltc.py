"""I4 LTC — Long-Tail Calibration（长尾类别校准）。

采用「有效样本数」(Cui et al., CVPR 2019) 计算类别权重：
    w_c = (1 - beta) / (1 - beta ** n_c)
归一化到均值 1 后，仅对正样本类别加权。

实现方式（省显存、可靠）：
    monkey-patch `ultralytics.utils.loss.v8SegmentationLoss.__call__`，
    在 cls loss 处用 `F.binary_cross_entropy_with_logits(..., pos_weight=w)`，
    其中 w 为 (nc,) 的静态类别权重。

    pos_weight 只放大正样本（软标签 y>0）的 BCE 损失，对负样本（y=0）无影响；
    由于 TaskAlignedAssigner 给每个 anchor 仅分配一个真实类别（该列 y>0、其余 y=0），
    pos_weight 恰好只对每个 anchor 的真实类别列加权——语义正确且方向无误。

    相比「reduction=none + 显式类别掩码」的旧实现，pos_weight 不产生
    (B, N, nc) 的中间张量，显存峰值与原始 BCE 相当，避免 8GB 卡 OOM。

统计口径：从训练子集的实际标注文件（YOLO labels/*.txt）统计 n_c，
保证与训练数据完全一致，避免数据泄漏（不使用 val 标签）。
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def count_train_instances(yolo_dir: Path, num_classes: int) -> np.ndarray:
    """从 YOLO 训练集标签统计每个类别的实例数（0-based）。"""
    counts = np.zeros(num_classes, dtype=np.float64)
    label_dir = Path(yolo_dir) / "labels" / "train"
    files = sorted(label_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"未找到训练标签: {label_dir}")
    for f in files:
        for line in f.read_text("utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            c = int(parts[0])
            if 0 <= c < num_classes:
                counts[c] += 1
    return counts


def effective_number_weights(counts, beta=0.999, max_weight=5.0, min_weight=0.5):
    """Cui et al. 有效样本数权重，归一化至均值 1。"""
    c = np.asarray(counts, dtype=np.float64)
    c = np.maximum(c, 1.0)
    eff = (1.0 - beta) / (1.0 - np.power(beta, c))
    w = eff / eff.mean()
    return np.clip(w, min_weight, max_weight)


def install_ltc_loss(yolo_model, counts, beta=0.999, max_weight=5.0):
    """monkey-patch v8SegmentationLoss.__call__，用 pos_weight 注入类别加权 cls loss。

    必须在 model.train() 之前调用。返回权重字典（含类别实例数与权重）。
    """
    from ultralytics.utils.loss import v8SegmentationLoss
    from ultralytics.utils.tal import make_anchors

    weights = effective_number_weights(counts, beta=beta, max_weight=max_weight)
    pos_weight = torch.as_tensor(weights, dtype=torch.float32)

    def _weighted_call(self, preds, batch):
        """复制原 __call__，仅把 cls loss 从均值 BCE 换成 pos_weight 加权 BCE。"""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, self.nc), 1)

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-seg.pt data=coco8.yaml'.\n"
                "Verify your dataset is a correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # ---- LTC：pos_weight 类别加权 cls loss（省显存，无额外 (B,N,nc) 张量）----
        pw = pos_weight.to(device=self.device, dtype=dtype)
        loss[2] = F.binary_cross_entropy_with_logits(
            pred_scores, target_scores.to(dtype), reduction="none", pos_weight=pw
        ).sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]
            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.box
        loss[2] *= self.hyp.cls
        loss[3] *= self.hyp.dfl

        return loss.sum() * batch_size, loss.detach()

    v8SegmentationLoss.__call__ = _weighted_call

    return {
        "class_counts": [int(x) for x in counts],
        "beta": beta,
        "max_weight": max_weight,
        "class_weights": [round(float(x), 4) for x in weights],
    }
