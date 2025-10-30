import argparse
import sys
import time
import json
import math
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Try clear warning message
try:
    from torch.amp import autocast, GradScaler
except Exception:
    from torch.cuda.amp import autocast, GradScaler
    
from modules import UNet
from dataset import build_dataloaders


def load_config(path: str) -> Dict[str, Any]:
    """
    Load YAML config into dict. Return {} if missing/invalid.
    """
    p = Path(path)
    if not p.exists():
        print(f"Config file not found: {p.resolve()}")
        return {}
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def set_seed(seed: int = 44) -> None:
    """
    Make results repeatable across Python/NumPy/PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_device(dev: str = "auto") -> torch.device:
    """
    Decide device. When 'auto': CUDA > MPS > CPU.
    """
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev)


def config_check(cfg: Dict[str, Any]) -> None:
    """
    Print existence of data root and sub dirs.
    """
    print("== Path sanity check ==")
    data = cfg["data"]
    root = Path(data["root"]).expanduser()
    print(f"root: {root}  ->  {'EXISTS' if root.exists() else 'MISSING!'}")
    keys = ["train_images", "train_masks", "val_images", "val_masks", "test_images", "test_masks"]
    for k in keys:
        sub = data.get(k)
        if sub is None:
            print(f"{k:<12}: (not provided)")
            continue
        p = root / sub
        print(f"{k:<12}: {p}  ->  {'EXISTS' if p.exists() else 'MISSING!'}")


def config_summary(cfg: Dict[str, Any], device: torch.device) -> None:
    """
    Print key hyperparameters at a glance.
    """
    print("== Config summary ==")
    print(f"  seed           : {cfg.get('seed')}")
    print(f"  device         : {device}")
    print(f"  image_size     : {cfg['data']['image_size']}")
    print(f"  in_channels    : {cfg['model']['in_channels']}")
    print(f"  num_classes    : {cfg['model']['num_classes']}")
    print(f"  base_channels  : {cfg['model'].get('base_channels', 32)}")
    print(f"  batch_size     : {cfg['train']['batch_size']}")
    print(f"  lr             : {cfg['train']['lr']}")
    print(f"  epochs         : {cfg['train'].get('epochs', 50)}")
    print(f"  amp            : {cfg['train'].get('amp', True)}")
    print(f"  augment        : {cfg['train'].get('augment', True)}")
    print(f"  save_dir       : {cfg['train'].get('save_dir', 'runs')}")


class DiceLoss(nn.Module):
    """
    Multi-class Dice loss over softmax prob & one-hot targets (macro average).
    Supports ignore_index in target.
    """
    def __init__(self, eps: float = 1e-6, ignore_index: int | None = None):
        super().__init__()
        self.eps = eps
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)

        if self.ignore_index is not None:
            valid = (target != self.ignore_index)
            safe_t = target.clone()
            safe_t[~valid] = 0
            mask = valid.unsqueeze(1).float()
            probs = probs * mask
        else:
            safe_t = target

        target_oh = torch.nn.functional.one_hot(safe_t, num_classes=probs.shape[1]) \
                     .permute(0, 3, 1, 2).float()

        if self.ignore_index is not None:
            target_oh = target_oh * mask

        dims = (0, 2, 3)
        inter = (probs * target_oh).sum(dims)
        denom = probs.sum(dims) + target_oh.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()  # minimize (1 - Dice)


class CombinedLoss(nn.Module):
    """
    CE + Dice (weights from config).
    """
    def __init__(self, ce_weight=0.5, dice_weight=0.5, ignore_index: int | None = None):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.wce  = float(ce_weight)
        self.wdi  = float(dice_weight)

    def forward(self, logits, target):
        return self.wce * self.ce(logits, target) + self.wdi * self.dice(logits, target)


@torch.no_grad()
def compute_per_class_dice(logits: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int | None = None):
    """
    Per-class Dice from hard predictions.
    If a class is absent in both pred & target, return Dice=1.0 for that class.
    """
    pred = torch.softmax(logits, dim=1).argmax(1)

    if ignore_index is not None:
        valid = (target != ignore_index)
    else:
        valid = None

    dices: List[float] = []
    for c in range(num_classes):
        if valid is None:
            pred_c = (pred == c)
            tgt_c  = (target == c)
        else:
            pred_c = (pred == c) & valid
            tgt_c  = (target == c) & valid

        inter = (pred_c & tgt_c).sum().item()
        denom = pred_c.sum().item() + tgt_c.sum().item()
        dice = (2.0 * inter / denom) if denom > 0 else 1.0
        dices.append(float(dice))
    return np.array(dices, dtype=np.float32)


def loss_from_logits(logits, masks, criterion):
    """
    Support deep supervision list of logits.
    """
    if isinstance(logits, (list, tuple)):
        weights = [1.0, 0.5, 0.25, 0.125][:len(logits)]
        return sum(w * criterion(l, masks) for w, l in zip(weights, logits))
    return criterion(logits, masks)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[GradScaler],
    use_amp: bool,
) -> float:
    """
    One training epoch. Return average loss over samples.
    """
    model.train()
    running = 0.0
    for imgs, masks in loader:
        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with autocast(device.type, enabled=True, dtype=torch.float16):
                logits = model(imgs)
                loss = loss_from_logits(logits, masks, criterion)
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = loss_from_logits(logits, masks, criterion)
            loss.backward()
            optimizer.step()

        running += loss.item() * imgs.size(0)
    return running / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: Optional[DataLoader], device: torch.device, num_classes: int, ignore_index: int | None = None):
    """
    Evaluate loader and return dict: mean, min, per_class, seen.
    """
    if loader is None or len(loader) == 0:
        return {"mean": 0.0, "min": 0.0, "per_class": [0.0] * num_classes, "seen": 0}
    
    model.eval()
    dice_batches: List[np.ndarray] = []
    seen = 0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(imgs)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        dice_batches.append(
            compute_per_class_dice(logits, masks, num_classes, ignore_index=ignore_index)
        )
        seen += imgs.size(0)
    
    dices = np.stack(dice_batches, axis=0).mean(axis=0)
    return {"mean": float(dices.mean()), "min": float(dices.min()), "per_class": dices.tolist(), "seen": int(seen)}


def one_batch_sanity_check(model: nn.Module, loader: Optional[DataLoader], device: torch.device, num_classes: int) -> Tuple[int,int,int,int]:
    """
    Run one forward pass to verify logits shape [B,C,H,W] and channel count.
    """
    if loader is None:
        raise RuntimeError("Sanity check failed: DataLoader is None.")

    model.eval()
    for imgs, masks in loader:
        imgs = imgs.to(device)
        with torch.no_grad():
            logits = model(imgs)
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        assert logits.ndim == 4 and logits.shape[1] == num_classes, "Bad logits shape or channel count."
        _ = torch.softmax(logits, dim=1).argmax(1)  # quick path check
        return tuple(logits.shape)
    raise RuntimeError("Sanity check failed: DataLoader yielded no batches.")


def main():
    parser = argparse.ArgumentParser(description="UNet training/evaluation with checkpoint saving.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--dry-run", action="store_true", help="Run a one-batch forward check and exit.")
    parser.add_argument("--ckpt", type=str, default="", help="Evaluate a specific checkpoint and exit.")
    args = parser.parse_args()

    # Load & basic checks
    cfg = load_config(args.config)
    if not cfg:
        print("[ERROR] Please create a config file (e.g., configs/default.yaml)")
        sys.exit(1)
    for sec in ["data", "model", "train"]:
        if sec not in cfg:
            print(f"[ERROR] Missing '{sec}' section in config."); sys.exit(1)

    device = set_device(cfg.get("device", "auto"))
    set_seed(cfg.get("seed", 44))
    config_check(cfg); config_summary(cfg, device)

    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader   = loaders.get("val", None)
    test_loader  = loaders.get("test", None)
    train_N = len(train_loader.dataset)
    val_N   = len(val_loader.dataset) if val_loader is not None else 0
    bsz     = getattr(train_loader, "batch_size", None)
    drop    = getattr(train_loader, "drop_last", False)

    def expected_batches(N, bs, drop_last=False):
        if bs is None: 
            return "unknown"
        return N // bs if drop_last else math.ceil(N / bs)

    print(f"[info] train size={train_N} | batch_size={bsz} | expected_train_batches={expected_batches(train_N, bsz, drop)} (drop_last={drop})")
    print(f"[info]   val size={val_N}   | batch_size={bsz} | expected_val_batches={expected_batches(val_N, bsz, False)}")

    # Model
    mcfg, tcfg = cfg["model"], cfg["train"]
    model = UNet(
        input_channel=mcfg["in_channels"],
        num_class=mcfg["num_classes"],
        base_channel=mcfg.get("base_channels", 32),
        norm=mcfg.get("norm", "batch"),
        dropout=mcfg.get("dropout", 0.0),
        deep_supervision=mcfg.get("deep_supervision", False),
    ).to(device)

    # Dry-run (shape check) and exit
    if args.dry_run:
        _ = one_batch_sanity_check(model, val_loader or train_loader, device, mcfg["num_classes"])
        print("Sanity checks passed. Exiting.")
        return

    # Optimizer & loss
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
    )
    ig = cfg.get("data", {}).get("ignore_index", None)
    if ig is None:
        ig = cfg.get("train", {}).get("ignore_index", None)
    criterion = CombinedLoss(
        ce_weight=float(tcfg.get("ce_weight", 0.5)),
        dice_weight=float(tcfg.get("dice_weight", 0.5)),
        ignore_index=ig
    )

    # AMP
    use_amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)

    # Save dir / best ckpt path
    save_dir = Path(tcfg.get("save_dir", "runs")); save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.ckpt"

    # Evaluate a given checkpoint and exit
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.exists():
            print(f"Checkpoint not found: {ckpt_path}"); return
        data = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(data["model_state"])
        eval_loader = test_loader if test_loader is not None else val_loader
        res = evaluate(model, eval_loader, device, mcfg["num_classes"], ignore_index=ig)
        print("Per-class Dice:", " ".join(f"{d:.4f}" for d in res["per_class"]))
        print(f"Mean Dice: {res['mean']:.4f} | Min Dice: {res['min']:.4f}")
        return

    # Final shape sanity before training
    _ = one_batch_sanity_check(model, val_loader or train_loader, device, mcfg["num_classes"])

    # Training loop
    epochs = int(tcfg.get("epochs", 50))
    history = {"train_loss": [], "val_mean_dice": [], "val_min_dice": []}
    best_min_dice = -1.0

    print(f"[TRAIN] device={device} | epochs={epochs} | optimizer=AdamW | amp={use_amp}")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp)

        # Evaluate on val if present; otherwise train (for visibility only)
        eval_loader = val_loader if val_loader is not None else train_loader
        eval_scope  = "val" if val_loader is not None else "train"
        val_res     = evaluate(model, eval_loader, device, mcfg["num_classes"], ignore_index=ig)

        history["train_loss"].append(train_loss)
        history["val_mean_dice"].append(val_res["mean"])
        history["val_min_dice"].append(val_res["min"])

        # Save best by "minimum per-class Dice" (strongest fairness constraint)
        if val_res["min"] > best_min_dice:
            best_min_dice = val_res["min"]
            torch.save(
                {
                    "cfg": cfg,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": ep,
                    "val_min_dice": best_min_dice,
                },
                best_path,
            )

        dt = time.time() - t0
        per_class_str = " ".join(f"{d:.3f}" for d in val_res["per_class"])
        print(
            f"[E{ep:03d}] loss={train_loss:.4f} | {eval_scope}(mean/min)={val_res['mean']:.4f}/{val_res['min']:.4f} | "
            f"{eval_scope}_per_class=[{per_class_str}] | {dt:.1f}s"
        )

        # Save learning curves
        with open(save_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    # Plot curves (best-effort)
    try:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(7, 4))
        ax1 = fig.add_subplot(111)
        ax1.plot(history["train_loss"], label="train_loss")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("loss")
        ax2 = ax1.twinx()
        ax2.plot(history["val_mean_dice"], label="val_mean_dice")
        ax2.plot(history["val_min_dice"],  label="val_min_dice", linestyle="--")
        ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(save_dir / "curves.png", dpi=150)
        plt.close(fig)
        print(f"[viz] curves saved to {str((save_dir / 'curves.png').resolve())}")
    except Exception as e:
        print(f"[viz] plotting skipped: {e}")

    # Load best for final test (if available)
    if best_path.exists():
        data = torch.load(best_path, map_location="cpu")
        model.load_state_dict(data["model_state"])

    if test_loader is not None:
        res = evaluate(model, test_loader, device, mcfg["num_classes"], ignore_index=ig)
        print("[TEST] Per-class Dice:", " ".join(f"{d:.4f}" for d in res["per_class"]))
        print(f"[TEST] Mean Dice: {res['mean']:.4f} | Min Dice: {res['min']:.4f}")
    else:
        print("[TEST] No test set; skipping.")

if __name__ == "__main__":
    main()
