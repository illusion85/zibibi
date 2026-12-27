"""
fetch_mmdet_configs.py — 经 gh-proxy 递归下载 mmdetection v3.3.0 官方 configs 及其 _base_ 依赖。

GitHub 直连不可达，gh-proxy.com 可访问 raw.githubusercontent.com。
仅下载模型训练所需 config（不修改、不臆造），保存到 configs/mmdet/。

用法：
  python scripts/fetch_mmdet_configs.py
"""
import re
from pathlib import Path

import requests
import urllib3

urllib3.disable_warnings()
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "configs" / "mmdet"
BASE = "https://gh-proxy.com/https://raw.githubusercontent.com/open-mmlab/mmdetection/v3.3.0/configs/"

TARGETS = [
    "faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py",
    "mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py",
    "rtmdet/rtmdet-ins_m_8xb32-300e_coco.py",
]


def fetch(rel, visited):
    rel = rel.replace("\\", "/")
    while rel.startswith("../"):
        rel = rel[3:]
    if rel in visited:
        return
    visited.add(rel)
    dst = DEST / rel
    if not dst.exists():
        r = requests.get(BASE + rel, verify=False, timeout=60)
        if r.status_code != 200:
            print(f"[miss] {r.status_code} {rel}")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(r.content)
        print(f"[ok] {rel} ({len(r.content)} B)")
    else:
        print(f"[exists] {rel}")
    text = dst.read_text("utf-8", errors="ignore")
    # 解析 _base_ 列表中的相对路径（仅 .py）
    cur_dir = Path(rel).parent
    for m in re.finditer(r"['\"]([^'\"]+\.py)['\"]", text):
        ref = m.group(1)
        if ref.startswith("_base_") or ref.startswith("./") or ref.startswith("../"):
            base_ref = (cur_dir / ref).as_posix()
            while "../" in base_ref:
                # 去掉向上回退与紧邻的目录段
                parts = base_ref.split("/")
                idx = parts.index("..")
                if idx == 0:
                    parts = parts[1:]
                else:
                    parts = parts[:idx - 1] + parts[idx + 1:]
                base_ref = "/".join(parts)
            fetch(base_ref, visited)


def main():
    visited = set()
    for t in TARGETS:
        fetch(t, visited)
    print(f"[done] 共 {len(visited)} 个 config 文件 -> {DEST}")


if __name__ == "__main__":
    main()
