"""Configuration loading, experiment registry and reproducibility helpers."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = cfg.get("base")
    if base:
        base_path = ROOT / base if not Path(base).is_absolute() else Path(base)
        cfg = deep_merge(yaml.safe_load(base_path.read_text(encoding="utf-8")),
                         {k: v for k, v in cfg.items() if k != "base"})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


# E1-E5 share identical data split, epochs, optimizer, augmentation and evaluation.
# Ablation A/B/C/D correspond exactly to E1/E3/E4/E5 (same trained weights, no extra training).
EXPERIMENT_SPECS: dict[str, dict] = {
    "E1": {"config": "configs/unet.yaml", "tag": "E1_UNet_CE_Dice"},
    "E2": {"config": "configs/attention_unet.yaml", "tag": "E2_AttentionUNet_CE_Dice"},
    "E3": {"config": "configs/unet.yaml", "tag": "E3_UNet_CE_FTL",
           "overrides": {"experiment": "E3_UNet_CE_FTL", "model": {"boundary_branch": False},
                         "loss": {"name": "ce_ft", "ft_weight": 1.0, "alpha": 0.3, "beta": 0.7,
                                  "gamma": 1.5, "ce_class_weights": [0.2, 0.8, 2.0],
                                  "ft_class_weights": [0.2, 0.5, 1.3]}}},
    "E4": {"config": "configs/unet.yaml", "tag": "E4_UNet_CE_Dice_Boundary",
           "overrides": {"experiment": "E4_UNet_CE_Dice_Boundary", "model": {"boundary_branch": True},
                         "loss": {"name": "ce_dice_boundary", "ce_weight": 0.4, "dice_weight": 0.4,
                                  "boundary_weight": 0.2, "ce_class_weights": [0.2, 0.8, 2.0],
                                  "boundary_dice_weight": 0.5}}},
    "E5": {"config": "configs/proposed_model.yaml", "tag": "E5_Proposed_CE_FTL_Boundary"},
}
ABLATION_MAP = {"A": "E1", "B": "E3", "C": "E4", "D": "E5"}


def get_experiment_cfg(exp_id: str) -> dict:
    spec = EXPERIMENT_SPECS[exp_id]
    return load_config(spec["config"], spec.get("overrides"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def save_json(obj, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
