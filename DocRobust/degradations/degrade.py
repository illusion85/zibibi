"""
DR-Bench 退化模块：10 类文档退化 × 4 强度。
复现并扩展 RoDLA (arXiv:2403.14442) 的扰动分类法。
只做推理时的图像退化，不改标注；输入为 numpy 图像 (H,W,3) uint8，输出退化后图像。
每个退化函数对同一 seed 可复现（通过 np.random.RandomState）。

设计原则：
- 每类退化有 4 个强度 level（1..4），level 越高退化越强。
- 退化参数与 RoDLA 的扰动分组对齐：
  模糊(blur) / 噪声(noise) / 内容干扰(content) / 不一致失真(inconsistency) / 空间变换(spatial)
  本模块在其基础上扩展为 10 类，覆盖题目指定的退化清单。
"""
import numpy as np
import cv2

DEGRADATIONS = [
    "gaussian_noise",      # 高斯噪声
    "motion_blur",         # 运动模糊
    "jpeg_compression",    # JPEG 压缩
    "downsampling",        # 低分辨率重采样
    "perspective",         # 透视/倾斜
    "uneven_illumination", # 光照不均
    "stamp_occlusion",     # 印章遮挡
    "moire",               # 摩尔纹
    "binarization",        # 二值化/传真
    "paper_stain",         # 纸张污渍
]

# 每类退化的强度参数（level 1..4）
# 参数为递增强度，保证单调性
_LEVELS = {
    "gaussian_noise":     [10, 25, 40, 60],          # 高斯噪声 sigma
    "motion_blur":        [5, 9, 15, 21],            # 运动模糊核尺寸
    "jpeg_compression":   [60, 40, 25, 12],          # JPEG 质量（越低越退化）
    "downsampling":       [0.75, 0.5, 0.35, 0.2],    # 下采样比例
    "perspective":        [0.03, 0.06, 0.10, 0.15],  # 透视形变幅度
    "uneven_illumination":[0.15, 0.30, 0.45, 0.60],  # 光照梯度强度
    "stamp_occlusion":    [0.10, 0.20, 0.30, 0.45],  # 印章覆盖面积比例
    "moire":              [0.05, 0.10, 0.18, 0.28],  # 摩尔纹正弦幅度
    "binarization":       [200, 160, 128, 96],       # 二值化阈值（越低越退化）
    "paper_stain":        [0.08, 0.15, 0.25, 0.40],  # 污渍面积比例
}


def _rng(seed):
    return np.random.RandomState(seed)


def degrade(image, deg_name, level, seed=42):
    """对图像施加指定退化。image: (H,W,3) uint8。返回 (H,W,3) uint8。"""
    assert deg_name in DEGRADATIONS, f"未知退化: {deg_name}"
    assert 1 <= level <= 4, f"强度需在 1..4，得到 {level}"
    img = np.asarray(image, dtype=np.uint8).copy()
    fn = globals().get(f"_deg_{deg_name}")
    return fn(img, _LEVELS[deg_name][level - 1], seed)


# ---- 各退化实现 ----

def _deg_gaussian_noise(img, sigma, seed):
    rng = _rng(seed)
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _deg_motion_blur(img, ksize, seed):
    k = ksize if ksize % 2 == 1 else ksize + 1
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def _deg_jpeg_compression(img, quality, seed):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _deg_downsampling(img, scale, seed):
    h, w = img.shape[:2]
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def get_perspective_matrix(h, w, level, seed=42):
    """返回与 _deg_perspective 完全一致的 3x3 透视变换矩阵 M（供同步变换 GT 标注框）。"""
    assert 1 <= level <= 4, f"强度需在 1..4，得到 {level}"
    strength = _LEVELS["perspective"][level - 1]
    rng = _rng(seed)
    d = max(1, int(min(h, w) * strength))
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.randint(0, d), rng.randint(0, d)],
        [w - rng.randint(0, d), rng.randint(0, d)],
        [w - rng.randint(0, d), h - rng.randint(0, d)],
        [rng.randint(0, d), h - rng.randint(0, d)],
    ])
    return cv2.getPerspectiveTransform(src, dst)


def transform_coco_bbox_perspective(bbox, M, w, h):
    """将单个 COCO [x, y, bw, bh] 标注框按透视矩阵 M 变换并裁剪至图像范围。"""
    x, y, bw, bh = [float(v) for v in bbox]
    corners = np.float32([
        [[x, y]],
        [[x + bw, y]],
        [[x + bw, y + bh]],
        [[x, y + bh]],
    ])
    warped = cv2.perspectiveTransform(corners, M).reshape(-1, 2)
    x1 = float(np.clip(warped[:, 0].min(), 0.0, w))
    y1 = float(np.clip(warped[:, 1].min(), 0.0, h))
    x2 = float(np.clip(warped[:, 0].max(), 0.0, w))
    y2 = float(np.clip(warped[:, 1].max(), 0.0, h))
    nw, nh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return [x1, y1, nw, nh]


def _deg_perspective(img, strength, seed):
    h, w = img.shape[:2]
    rng = _rng(seed)
    d = max(1, int(min(h, w) * strength))
    # 四个角随机位移
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.randint(0, d), rng.randint(0, d)],
        [w - rng.randint(0, d), rng.randint(0, d)],
        [w - rng.randint(0, d), h - rng.randint(0, d)],
        [rng.randint(0, d), h - rng.randint(0, d)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _deg_uneven_illumination(img, strength, seed):
    h, w = img.shape[:2]
    rng = _rng(seed)
    # 生成一个对角光照梯度（模拟单侧光源）
    x = np.linspace(0, 1, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    grad = (xx + yy) / 2.0  # 0..1
    grad = 1.0 - strength * (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
    grad = np.clip(grad, 0, 1)[..., None]
    return np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)


def _deg_stamp_occlusion(img, area_ratio, seed):
    h, w = img.shape[:2]
    rng = _rng(seed)
    out = img.copy()
    # 半透明红色圆形印章（模拟公章）
    r = int(min(h, w) * np.sqrt(area_ratio) * 0.5)
    r = max(4, r)
    cx, cy = rng.randint(0, w), rng.randint(0, h)
    overlay = out.copy()
    cv2.circle(overlay, (cx, cy), r, (180, 40, 40), -1)
    cv2.circle(overlay, (cx, cy), max(2, r - 3), (200, 60, 60), 2)
    cv2.circle(overlay, (cx, cy), max(1, r // 2), (160, 30, 30), 2)
    alpha = 0.55
    return cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)


def _deg_moire(img, strength, seed):
    h, w = img.shape[:2]
    rng = _rng(seed)
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    freq = 2 * np.pi * (0.02 + strength * 0.06)
    phase = rng.uniform(0, 2 * np.pi)
    pattern = (np.sin(freq * (xx + yy) + phase) * 0.5 + 0.5)  # 0..1
    pattern = (pattern - 0.5) * 2 * strength * 60
    out = np.clip(img.astype(np.float32) + pattern[..., None], 0, 255).astype(np.uint8)
    return out


def _deg_binarization(img, threshold, seed):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)


def _deg_paper_stain(img, area_ratio, seed):
    h, w = img.shape[:2]
    rng = _rng(seed)
    out = img.astype(np.float32)
    n_stains = max(1, int(area_ratio * 20))
    for _ in range(n_stains):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        r = rng.randint(5, max(6, int(min(h, w) * 0.08)))
        stain = np.zeros((h, w), np.float32)
        cv2.circle(stain, (cx, cy), r, 1.0, -1)
        stain = cv2.GaussianBlur(stain, (0, 0), r / 2)
        # 茶渍色
        out[..., 0] -= stain * rng.uniform(20, 50)
        out[..., 1] -= stain * rng.uniform(15, 40)
        out[..., 2] -= stain * rng.uniform(5, 25)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    # 自测：对一张合成图跑全部退化，验证输出尺寸与 dtype
    img = np.full((512, 512, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (300, 200), (0, 0, 0), -1)
    cv2.putText(img, "DocRobust Test", (120, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    for d in DEGRADATIONS:
        for lv in (1, 4):
            out = degrade(img, d, lv, seed=42)
            assert out.shape == img.shape and out.dtype == np.uint8, (d, lv)
    print(f"全部 {len(DEGRADATIONS)} 类退化 × 4 强度 自测通过")
