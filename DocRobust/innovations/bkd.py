"""I3 BKD — Boundary Knowledge Distillation（边界知识蒸馏）。

教师模型（如 YOLOv8s-seg，冻结参数）与学生模型（YOLOv8n-seg）在同一批
训练图像上前向传播；二者各自把 top-K 高置信度 mask 系数与原型mask
组合成「前景概率图」F ∈ (B, H, W)：

    F = 1 - Π_k (1 - sigmoid(proto · mc_k))

以教师前景图的 Sobel 梯度幅值作为边界权重 B：

    B = |∇F_teacher| / Σ|∇F_teacher|

蒸馏损失为边界加权的二元交叉熵 + 轻度前景一致性正则：

    L_BKD = λ * mean( B * BCE(F_student, F_teacher) )
            + 0.1 * λ * mean( F_teacher * (F_student - F_teacher)^2 )

这样梯度主要集中在版面元素的边缘/轮廓区域，直接服务于边界定位与分割质量，
而非仅蒸馏分类logits。教师与学生的原型图分辨率不同时自动插值对齐。
"""
import torch
import torch.nn.functional as F


def _sobel_boundary(maps: torch.Tensor) -> torch.Tensor:
    """计算 (B,1,H,W) 前景图的 Sobel 梯度幅值并归一化为概率权重。"""
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      device=maps.device, dtype=maps.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    x = maps.unsqueeze(1)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return mag / (mag.sum(dim=(1, 2, 3), keepdim=True) + 1e-6)


class BoundaryAwareDistillation:
    def __init__(self, teacher, lam=1.0, topk=24, fg_reg=0.1):
        self.teacher = teacher.eval().requires_grad_(False)
        self.lam = float(lam)
        self.topk = int(topk)
        self.fg_reg = float(fg_reg)

    @staticmethod
    def _fg_map(proto, mc, conf, topk):
        """proto:(B,nm,H,W), mc:(B,nm,N), conf:(B,N) -> (B,H,W) 前景概率图。"""
        bsz, nm, h, w = proto.shape
        k = min(topk, conf.shape[1])
        idx = conf.topk(k, dim=1).indices                       # (B,K)
        out = []
        for b in range(bsz):
            mc_b = mc[b, :, idx[b]].T                            # (K,nm)
            logits = torch.einsum("kn,bnhw->bkhw", mc_b, proto[b:b + 1])[0]  # (K,H,W)
            prob = torch.sigmoid(logits)
            out.append(1.0 - torch.prod(1.0 - prob, dim=0))      # (H,W)
        return torch.stack(out, dim=0)

    @torch.no_grad()
    def _teacher_fg(self, imgs):
        """imgs: (B,3,H,W) 归一化后的训练输入张量。"""
        out = self.teacher(imgs)
        # eval 模式 Segment.forward -> (torch.cat([x[0], mc], 1), (raw_feats, mc, proto))
        det_mc, proto = out[0], out[1][2]
        nc = self.teacher.model[-1].nc
        nm = self.teacher.model[-1].nm
        cls = det_mc[:, 4:4 + nc, :]                             # (B,nc,N)
        conf = cls.max(dim=1).values                             # (B,N)
        mc = det_mc[:, -nm:, :]                                  # (B,nm,N)
        return self._fg_map(proto, mc, conf, self.topk)

    def __call__(self, preds, batch):
        # 训练模式 Segment.forward -> (feats, mc, proto)
        feats, mc, proto = preds if len(preds) == 3 else preds[1]
        no = feats[0].shape[1]
        head = self.teacher.model[-1]
        reg_max = head.reg_max
        # 与 v8SegmentationLoss 一致地拼接各尺度检测头
        pred_all = torch.cat([xi.view(feats[0].shape[0], no, -1) for xi in feats], 2)
        pred_scores = pred_all[:, reg_max * 4:, :].transpose(1, 2).contiguous()  # (B,N,nc)
        s_conf = pred_scores.max(dim=2).values
        s_fg = self._fg_map(proto, mc, s_conf, self.topk)        # (B,Hs,Ws)

        with torch.cuda.amp.autocast(enabled=False):
            t_fg = self._teacher_fg(batch["img"]).float()
            if tuple(s_fg.shape[-2:]) != tuple(t_fg.shape[-2:]):
                s_fg = F.interpolate(s_fg.unsqueeze(1), t_fg.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
            s_fg = s_fg.float().clamp(1e-6, 1.0 - 1e-6)
            t_fg = t_fg.clamp(1e-6, 1.0 - 1e-6)
            bw = _sobel_boundary(t_fg)
            bce = F.binary_cross_entropy(s_fg, t_fg, reduction="none")
            boundary_term = (bw * bce).sum(dim=(1, 2, 3)).mean()
            fg_term = (t_fg * (s_fg - t_fg).pow(2)).mean()
            return self.lam * (boundary_term + self.fg_reg * fg_term)


class BKDCriterion:
    """包装原 loss：保留 4 项基础损失 + 追加第 5 项 bkd_loss。"""

    def __init__(self, base_criterion, bkd: BoundaryAwareDistillation):
        self.base = base_criterion
        self.bkd = bkd

    def __call__(self, preds, batch):
        total, items = self.base(preds, batch)
        d = self.bkd(preds, batch)
        return total + d, torch.cat([items, d.detach().reshape(1)])


def install_bkd_loss(yolo_model, teacher, lam=1.0, topk=24):
    """延迟注入 BKD 到 YOLO 的 criterion 初始化（须在 model.train() 之前调用）。"""
    seg_model = yolo_model.model
    orig_init = seg_model.init_criterion

    def _init_with_bkd():
        base = orig_init()
        bkd = BoundaryAwareDistillation(teacher, lam=lam, topk=topk)
        return BKDCriterion(base, bkd)

    seg_model.init_criterion = _init_with_bkd
