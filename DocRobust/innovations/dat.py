"""I2 DAT — Degradation-Aware Training（退化感知课程增广）。

在 ultralytics 训练数据管线的最前端注入 DR-Bench 同源退化算子
（degradations/degrade.py），使训练图像在送入 LetterBox / Mosaic 之前先被退化。
标注坐标不变（所有退化均保持图像尺寸），因此分割/检测标签保持有效。

课程策略：
  - progressive: 强度 level 随 epoch 由 1 线性升至 4（由弱到强）
  - fixed:       所有 epoch 使用固定强度
  - uniform:     每样本在 1..4 中确定性均匀采样（用于消融对比）

每个样本的退化类型与强度由 (im_file, seed, epoch) 的哈希确定，
保证同一配置可复现，且不同 epoch 会看到不同的退化组合。
"""
import hashlib
import numpy as np
import cv2

from degradations.degrade import DEGRADATIONS, degrade


class DATState:
    def __init__(self, mode="progressive", p=0.5, fixed_level=2, seed=42,
                 epochs=20, degradations=None):
        assert mode in ("progressive", "fixed", "uniform"), mode
        assert 0.0 <= p <= 1.0
        self.mode = mode
        self.p = float(p)
        self.fixed_level = int(fixed_level)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.epoch = 0
        self.degradations = list(degradations or DEGRADATIONS)
        self.applied_count = 0
        self.total_count = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def level_for(self, epoch, h):
        if self.mode == "progressive":
            return min(4, 1 + int(3 * epoch / max(1, self.epochs - 1)))
        if self.mode == "fixed":
            return self.fixed_level
        return 1 + (h // len(self.degradations)) % 4

    @staticmethod
    def _hash(path, seed, epoch):
        key = f"{path}|{seed}|{epoch}".encode("utf-8")
        return int(hashlib.md5(key).hexdigest()[:8], 16)

    def apply_rgb(self, img_rgb, path):
        """对 RGB uint8 图像施加退化；按概率 p 决定是否真正退化。"""
        self.total_count += 1
        h = self._hash(path, self.seed, self.epoch)
        rng = np.random.RandomState(h)
        if rng.rand() >= self.p:
            return img_rgb
        deg = self.degradations[h % len(self.degradations)]
        level = self.level_for(self.epoch, h)
        self.applied_count += 1
        return degrade(img_rgb, deg, level, seed=h)

    def describe(self):
        return {
            "mode": self.mode, "p": self.p, "fixed_level": self.fixed_level,
            "seed": self.seed, "epochs": self.epochs,
            "degradations": self.degradations,
            "applied_count": self.applied_count, "total_count": self.total_count,
        }


class DATTransform:
    """注入到 YOLODataset.build_transforms 最前端的调用对象。"""

    def __init__(self, state: DATState):
        self.state = state

    def __call__(self, label):
        img_bgr = label["img"]  # ultralytics 内部为 BGR uint8
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        path = str(label.get("im_file", ""))
        out_rgb = self.state.apply_rgb(rgb, path)
        label["img"] = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        return label


def install_dat(state: DATState):
    """进程内挂载 DAT 到 YOLODataset.build_transforms，返回原始方法以便恢复。"""
    from ultralytics.data.dataset import YOLODataset

    orig_build = YOLODataset.build_transforms

    def _wrapped_build(self, hyp=None):
        transforms = orig_build(self, hyp)
        if getattr(self, "augment", False):
            transforms.transforms.insert(0, DATTransform(state))
        return transforms

    YOLODataset.build_transforms = _wrapped_build
    return orig_build
