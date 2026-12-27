"""Training loop with tumor-aware sampling, AMP, cosine schedule and reproducible checkpointing."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import ROOT, get_device, save_json, set_seed
from datasets.lits_dataset import LiTSSliceDataset
from datasets.sampler import LesionAwareSampler
from losses.combined_loss import build_loss
from models.proposed_unet import build_model
from trainers.evaluator import evaluate_cases


def load_split(path: str | Path) -> dict:
    d = json.loads((ROOT / path if not Path(path).is_absolute() else Path(path)).read_text(encoding="utf-8"))
    return d["splits"] if "splits" in d else d


@torch.no_grad()
def quick_validate(model, ds: LiTSSliceDataset, cfg: dict, device: torch.device, max_slices: int = 1200) -> dict:
    """Fast slice-level validation on all tumor-positive slices + random background slices."""
    model.eval()
    pos = [i for i, e in enumerate(ds.index_pool) if e["has_tumor"]]
    neg = [i for i, e in enumerate(ds.index_pool) if not e["has_tumor"]]
    rng = np.random.default_rng(9999)
    n_neg = min(len(neg), max(0, max_slices - len(pos)))
    idx = pos + rng.choice(neg, size=n_neg, replace=False).tolist() if n_neg else pos
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=cfg["eval"]["batch_size"], shuffle=False)
    inter = fp = fn = 0.0
    dice_vals = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"] and device.type == "cuda"):
            logits = model(x)["logits"]
        p = torch.argmax(logits, dim=1)
        for c in (1, 2):
            pm, gm = p == c, y == c
            t = (pm & gm).sum().item()
            f_ = (pm & ~gm).sum().item()
            n_ = (~pm & gm).sum().item()
            inter += t
            fp += f_
            fn += n_
            d = (2 * t) / (2 * t + f_ + n_) if (2 * t + f_ + n_) > 0 else 1.0
            if c == 2:
                dice_vals.append(d)
    tumor_dice = (2 * inter) / (2 * inter + fp + fn) if (2 * inter + fp + fn) > 0 else 0.0
    return {"val_tumor_dice": float(np.mean(dice_vals)), "val_tumor_dice_micro": tumor_dice,
            "val_n_slices": len(idx)}


def train_experiment(exp_id: str, cfg: dict, verbose: bool = True) -> dict:
    tag = cfg.get("experiment", exp_id)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    split = load_split(cfg["data"]["split_file"])
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    train_ds = LiTSSliceDataset(split["train"], proc_dir, cfg, split="train", seed=cfg["seed"])
    val_ds = LiTSSliceDataset(split["val"], proc_dir, cfg, split="val", seed=cfg["seed"])

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tcfg = cfg["train"]
    n_samples = tcfg["batches_per_epoch"] * tcfg["batch_size"]
    sampler = LesionAwareSampler(train_ds.index_pool, n_samples, tcfg["batch_size"],
                                 cfg["data"]["tumor_slice_oversample"], seed=cfg["seed"])
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=tcfg["num_workers"], pin_memory=device.type == "cuda")

    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    if tcfg["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"], eta_min=1e-6)
    else:
        scheduler = None
    scaler = torch.cuda.amp.GradScaler(enabled=tcfg["amp"] and device.type == "cuda")

    ckpt_dir = ROOT / tcfg["ckpt_dir"] / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / tcfg["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    history = {"experiment": exp_id, "tag": tag, "seed": cfg["seed"], "n_params": n_params,
               "device": str(device), "epochs": [], "best_val_tumor_dice": -1.0, "best_epoch": -1}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best = -1.0
    patience = 0
    t_start = time.perf_counter()

    for epoch in range(1, tcfg["epochs"] + 1):
        sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        model.train()
        ep_loss, t_ep = 0.0, time.perf_counter()
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            b = batch["boundary"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=tcfg["amp"] and device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y, b)
            scaler.scale(loss).backward()
            if tcfg["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            ep_loss += loss.item()
        ep_loss /= len(loader)
        if scheduler:
            scheduler.step()

        val = quick_validate(model, val_ds, cfg, device) if epoch % tcfg["val_every"] == 0 else {}
        rec = {"epoch": epoch, "train_loss": ep_loss,
               "lr": optimizer.param_groups[0]["lr"],
               "epoch_sec": time.perf_counter() - t_ep,
               **val}
        history["epochs"].append(rec)
        monitor = val.get("val_tumor_dice", -1.0)
        if monitor > best:
            best = monitor
            patience = 0
            history["best_val_tumor_dice"] = best
            history["best_epoch"] = epoch
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "epoch": epoch,
                        "best_val_tumor_dice": best, "n_params": n_params}, ckpt_dir / "best.pt")
        else:
            patience += 1
        if verbose:
            print(f"[{tag}] ep {epoch:02d}/{tcfg['epochs']} loss={ep_loss:.4f} "
                  f"valTumorDice={monitor:.4f} lr={rec['lr']:.2e} ({rec['epoch_sec']:.1f}s)", flush=True)
        if patience >= tcfg["early_stop_patience"] and epoch >= 10:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best={best:.4f} @ {history['best_epoch']})", flush=True)
            break

    history["total_train_sec"] = time.perf_counter() - t_start
    if device.type == "cuda":
        history["peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 1024**2
    save_json(history, log_dir / f"{tag}_history.json")

    # Load best checkpoint for full validation / test evaluation
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    val_summary = evaluate_cases(model, split["val"], cfg, tag, split="val",
                                 out_dir=ROOT / "results" / tag / "val")
    test_summary = evaluate_cases(model, split["test"], cfg, tag, split="test",
                                  out_dir=ROOT / "results" / tag / "test")
    save_json({"history": history, "val": val_summary, "test": test_summary,
               "n_params": n_params}, log_dir / f"{tag}_final.json")
    return {"tag": tag, "n_params": n_params, "val": val_summary, "test": test_summary, "history": history}
