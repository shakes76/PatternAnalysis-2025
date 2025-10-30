import argparse
import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from modules import UNet
from dataset import build_dataloaders
import math


def load_config(path: str):
    """
    Load config file into a dictionary.

    Returns:
        dict: empty if not found or failed to parse.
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
    Fix all relevant RNGs for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_device(dev: str = "auto") -> torch.device:
    """
    Decide which device to use.

    Priority when dev == "auto": 1.cuda, 2.apple silicon, 3.cpu
    """
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        
        # Add additional mps for apple
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev)


def config_check(cfg: Dict[str, Any]):
    """
    Check existence of data root and subdirectories defined in the config.
    Prints findings.
    """
    print("== Path sanity check ==")
    data = cfg["data"]
    root = Path(data["root"]).expanduser()
    print(f"root: {root}  ->  {'EXISTS' if root.exists() else 'MISSING!'}")
    keys = ["train_images", "train_masks", "val_images", "val_masks", "test_images", "test_masks"]
    for k in keys:
        sub = data.get(k)
        if sub is None:
            print(f"{k:<12}: (not provided in config)")
            continue
        p = root / sub
        print(f"{k:<12}: {p}  ->  {'EXISTS' if p.exists() else 'MISSING!'}")


def config_summary(cfg: Dict[str, Any], device: torch.device) -> None:
    """
    Print the most important hyperparameters in one place.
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



# Loss & Metrics
class DiceLoss(nn.Module):
    """
    Multi-class Dice loss (macro-average) over softmax probabilities and one-hot targets.
    """
    def __init__(self, eps: float = 1e-6, ignore_index: int | None = None):
        super().__init__()
        self.eps = eps
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, C, H, W]
            target: [B, H, W] integer class indices
        """
        # Convert logits to probability
        probs = torch.softmax(logits, dim=1)
        
        if self.ignore_index is not None:
            valid = (target != self.ignore_index)
            safe_t = target.clone()
            safe_t[~valid] = 0
        else:
            valid = None
            safe_t = target
        
        # Convert target to one hot align with channel dimension
        target_oh = torch.nn.functional.one_hot(safe_t, num_classes=probs.shape[1])\
                     .permute(0,3,1,2).float()
        if valid is not None:
            mask = valid.unsqueeze(1).float()
            probs     = probs * mask
            target_oh = target_oh * mask

        dims = (0,2,3)
        inter = (probs * target_oh).sum(dims)
        denom = probs.sum(dims) + target_oh.sum(dims)
        dice = (2*inter + self.eps) / (denom + self.eps)
        
        # 1 - macro Dice as loss
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Linear combination: CrossEntropyLoss + DiceLoss.

    Rationale:
        - CE is strong for per-pixel multi-class classification
        - Dice focuses on region overlap and helps with class imbalance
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
    Compute per-class Dice from hard predictions (argmax of softmax).
    If a class is absent in both prediction and target, return Dice=1.0 for that class.
    """
    pred = torch.softmax(logits, dim=1).argmax(1)

    valid = None
    if ignore_index is not None:
        valid = (target != ignore_index)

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
    scaler: Optional[torch.cuda.amp.GradScaler],
    use_amp: bool,
):
    import contextlib
    
    """
    Train for one epoch and return:
        (average training loss for that epoch, number of samples actually seen)
    """
    model.train()
    running = 0.0
    for imgs, masks in loader:
        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            amp_ctx = torch.amp.autocast("cuda", enabled=use_amp) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                logits = model(imgs)
                loss = loss_from_logits(logits, masks, criterion)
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
    Evaluate model and return dice statistics. 
    If loader is None or empty, return zeros.

    Returns:
        Dict[str, Any]: Average dice, minimum dice, dice list, and 'seen' sample count.
    """
    
    # If loader empty return 0
    if loader is None or len(loader) == 0:
        return {"mean": 0.0, "min": 0.0, "per_class": [0.0] * num_classes, "seen": 0}
    
    # evaluation mode, disable training-specific behaviors
    model.eval()
    dice_batches: List[np.ndarray] = []
    seen = 0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(imgs)
        
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
        
        # dice_batches.append(compute_per_class_dice(logits, masks, num_classes))
        dice_batches.append(
            compute_per_class_dice(logits, masks, num_classes, ignore_index=ignore_index)
        )
        seen += imgs.size(0)
    
    dices = np.stack(dice_batches, axis=0).mean(axis=0)
    return {"mean": float(dices.mean()), "min": float(dices.min()), "per_class": dices.tolist(), "seen": int(seen)}


def save_checkpoint(state: Dict[str, Any], path: Path):
    """
    Save a checkpoint to runs for predict
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def one_batch_sanity_check(
    model: nn.Module,
    loader: Optional[DataLoader],
    device: torch.device,
    num_classes: int
):
    """
    Run a single forward pass to verify output shape and channel count.

    Returns:
        Tuple[int, int, int, int]: (B, C, H, W) of the logits for the sanity batch.
    """
    
    # Boundary check
    if loader is None:
        raise RuntimeError("Sanity check failed: DataLoader is None.")

    model.eval()
    for imgs, masks in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        with torch.no_grad():
            logits = model(imgs)
        
        if isinstance(logits, (list, tuple)):
            logits = logits[0]
            
        assert logits.ndim == 4, f"Expected 4D logits, got shape: {tuple(logits.shape)}"
        assert logits.shape[1] == num_classes, (
            f"Model output channels ({logits.shape[1]}) != num_classes ({num_classes})."
        )
        _ = torch.softmax(logits, dim=1).argmax(1)  # ensure argmax path is valid
        return tuple(logits.shape)

    raise RuntimeError("Sanity check failed: DataLoader yielded no batches.")


def dry_run(cfg: Dict[str, Any]):
    """
    Dry run for self check. 
    Build dataloaders, model, and run a single forward pass to validate shapes.
    """
    device = set_device(cfg.get("device", "auto"))
    set_seed(cfg.get("seed", 44))
    config_check(cfg)
    config_summary(cfg, device)

    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader = loaders.get("val", None)
    test_loader = loaders.get("test", None)

    # UNet
    model = UNet(
        input_channel=cfg["model"]["in_channels"],
        num_class=cfg["model"]["num_classes"],
        base_channel=cfg["model"].get("base_channels", 32),

        norm=cfg["model"].get("norm", "batch"),
        dropout=cfg["model"].get("dropout", 0.0),
        deep_supervision=cfg["model"].get("deep_supervision", False),
    ).to(device)

    B, C, H, W = one_batch_sanity_check(model, val_loader or train_loader, device, cfg["model"]["num_classes"])
    print(f"[dry-run] Forward pass OK: logits shape = ({B}, {C}, {H}, {W})")


def main():
    parser = argparse.ArgumentParser(description="UNet training/evaluation with checkpoint saving.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--dry-run", action="store_true", help="Run a one-batch forward check and exit.")
    parser.add_argument("--test-only", action="store_true", help="Only evaluate a checkpoint (no training).")
    parser.add_argument("--ckpt", type=str, default="", help="Path to a checkpoint for --test-only or custom eval.")
    parser.add_argument("--device", type=str, default="", help="Override device from config (e.g., 'cuda:0')")
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)
    if not cfg:
        print("[ERROR] Please create and fill the config file, e.g., configs/default.yaml")
        sys.exit(1)

    # Minimal schema check
    for sec in ["data", "model", "train"]:
        if sec not in cfg:
            print(f"[ERROR] Missing '{sec}' section in config.")
            sys.exit(1)

    # Set device & seed
    device = set_device(args.device or cfg.get("device", "auto"))
    set_seed(cfg.get("seed", 44))

    # Path and hyperparam prints
    config_check(cfg)
    config_summary(cfg, device)

    # Dataloaders
    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader = loaders.get("val", None)
    test_loader = loaders.get("test", None)
    train_N = len(train_loader.dataset)
    val_N   = len(val_loader.dataset) if val_loader is not None else 0
    bsz     = getattr(train_loader, "batch_size", None)
    drop    = getattr(train_loader, "drop_last", False)

    def expected_batches(N, bs, drop_last=False):
        if bs is None: 
            return "unknown"
        return N // bs if drop_last else math.ceil(N / bs)

    print(f"[info] train size={train_N} | batch_size={bsz} | "
        f"expected_train_batches={expected_batches(train_N, bsz, drop)} (drop_last={drop})")
    print(f"[info]   val size={val_N} | batch_size={bsz} | "
        f"expected_val_batches={expected_batches(val_N, bsz, False)}")

    # Model
    mcfg, tcfg = cfg["model"], cfg["train"]
    
    # UNet
    model = UNet(
        input_channel=mcfg["in_channels"],
        num_class=mcfg["num_classes"],
        base_channel=mcfg.get("base_channels", 32),
        
        norm=cfg["model"].get("norm", "batch"),
        dropout=cfg["model"].get("dropout", 0.0),
        deep_supervision=cfg["model"].get("deep_supervision", False),
    ).to(device)

    # dry run
    if args.dry_run:
        _ = one_batch_sanity_check(model, val_loader or train_loader, device, mcfg["num_classes"])
        print("Sanity checks passed. Exiting.")
        return

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
    )
    
    # ig = cfg.get("train", {}).get("ignore_index", None)
    ig = (
        cfg.get("data", {}).get("ignore_index", None)
        if "data" in cfg else None
    )
    if ig is None:
        ig = cfg.get("train", {}).get("ignore_index", None)
    criterion = CombinedLoss(
        ce_weight=float(tcfg.get("ce_weight", 0.5)),
        dice_weight=float(tcfg.get("dice_weight", 0.5)),
        ignore_index=ig
    )

    # AMP scaler if exist
    use_amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None
    
    # Save checkpoints
    save_dir = Path(tcfg.get("save_dir", "runs"))
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.ckpt"

    # Evaluate a checkpoint and exit
    if args.test_only or args.ckpt:
        ckpt_path = Path(args.ckpt) if args.ckpt else best_path
        if not ckpt_path.exists():
            print(f"Checkpoint not found: {ckpt_path}")
            return
        data = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(data["model_state"])
        if test_loader is None:
            print("No test set provided; evaluating on validation set instead.")
            eval_loader = val_loader
        else:
            eval_loader = test_loader

        res = evaluate(model, eval_loader, device, mcfg["num_classes"], ignore_index=ig)
        print("Per-class Dice:", " ".join(f"{d:.4f}" for d in res["per_class"]))
        print(f"Mean Dice: {res['mean']:.4f} | Min Dice: {res['min']:.4f}")
        return

    # Self pre-check
    _ = one_batch_sanity_check(model, val_loader or train_loader, device, mcfg["num_classes"])
    
    # Training loop
    epochs = int(tcfg.get("epochs", 50))
    history = {"train_loss": [], "val_mean_dice": [], "val_min_dice": []}
    best_min_dice = -1.0

    print(f"[TRAIN] device={device} | epochs={epochs} | optimizer=AdamW | amp={use_amp}")
    for ep in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp)
        seen_train = len(train_loader.dataset)
        
        # Use validation set if available; therwise fall back to train set for metric visibility
        eval_loader = val_loader if val_loader is not None else train_loader
        eval_scope = "val" if val_loader is not None else "train"
        val_res = evaluate(model, eval_loader, device, mcfg["num_classes"], ignore_index=ig)
        # checkpoint
        history["train_loss"].append(train_loss)
        history["val_mean_dice"].append(val_res["mean"])
        history["val_min_dice"].append(val_res["min"])

        # Print how many samples were actually seen this epoch
        eval_N = val_N if eval_scope == "val" else train_N
        print(f"[epoch {ep}] seen_train={seen_train}/{train_N} "
              f"({seen_train/train_N*100:.1f}%) | batches={len(train_loader)}")
        print(f"seen_{eval_scope}={val_res.get('seen',0)}/{eval_N} "
              f"({(val_res.get('seen',0)/eval_N)*100:.1f}%) | batches={len(eval_loader)}")

        # Save best checkpoint based on min Dice across classes
        if val_res["min"] > best_min_dice:
            best_min_dice = val_res["min"]
            save_checkpoint(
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
            f"[E{ep:03d}] "
            f"loss={train_loss:.4f} | "
            f"{eval_scope}(mean/min)={val_res['mean']:.4f}/{val_res['min']:.4f} | "
            f"{eval_scope}_per_class=[{per_class_str}] | "
            f"{dt:.1f}s"
        )

        # History
        with open(save_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    
    try:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(7,4))
        ax1 = fig.add_subplot(111)
        ax1.plot(history["train_loss"], label="train_loss")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("loss")
        ax2 = ax1.twinx()
        ax2.plot(history["val_mean_dice"], label="val_mean_dice")
        ax2.plot(history["val_min_dice"],  label="val_min_dice", linestyle="--")
        ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
        fig.tight_layout()
        (save_dir / "curves.png").parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_dir / "curves.png", dpi=150)
        plt.close(fig)
        print(f"[viz] curves saved to {str((save_dir / 'curves.png').resolve())}")
    except Exception as e:
        print(f"[viz] plotting skipped due to: {e}")
        
    # Final testing using the best checkpoint if it exists
    if (save_dir / "best.ckpt").exists():
        data = torch.load(save_dir / "best.ckpt", map_location="cpu")
        model.load_state_dict(data["model_state"])

    if test_loader is not None:
        res = evaluate(model, test_loader, device, mcfg["num_classes"])
        print("[TEST] Per-class Dice:", " ".join(f"{d:.4f}" for d in res["per_class"]))
        print(f"[TEST] Mean Dice: {res['mean']:.4f} | Min Dice: {res['min']:.4f}")
    else:
        print("[TEST] No test set provided; skipping test evaluation.")


if __name__ == "__main__":
    main()
