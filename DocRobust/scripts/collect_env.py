"""采集真实硬件/库版本/随机种子，写入 outputs/environment.json。
禁止手写任何硬件或版本数字——全部运行时读取。
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "environment.json"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return f"ERROR: {e}"


def gpu_info():
    try:
        raw = sh("nvidia-smi --query-gpu=name,memory.total,driver_version "
                 "--format=csv,noheader")
        return raw
    except Exception:
        return "unavailable"


def lib_versions():
    mods = ["torch", "torchvision", "mmcv", "mmdet", "mmengine",
            "ultralytics", "transformers", "numpy", "cv2", "pycocotools",
            "sklearn", "scipy", "pandas", "faiss", "pytesseract"]
    out = {}
    for m in mods:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "installed (version attribute unavailable)")
        except Exception as e:
            out[m] = f"NOT_INSTALLED: {type(e).__name__}"
    return out


def main():
    cfg_seed = None
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text("utf-8"))
        # 兼容嵌套结构 global.seed 与旧顶层 seed
        cfg_seed = cfg.get("seed") or (cfg.get("global") or {}).get("seed")
    except Exception:
        pass
    data = {
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "gpu_nvidia_smi": gpu_info(),
        "torch_cuda_available": None,
        "torch_cuda_device_count": None,
        "libraries": lib_versions(),
        "config_seed": cfg_seed,
    }
    try:
        import torch
        data["torch_cuda_available"] = torch.cuda.is_available()
        data["torch_cuda_device_count"] = torch.cuda.device_count()
        if torch.cuda.is_available():
            data["torch_device_name"] = torch.cuda.get_device_name(0)
            data["torch_cuda_version"] = torch.version.cuda
    except Exception:
        pass
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
