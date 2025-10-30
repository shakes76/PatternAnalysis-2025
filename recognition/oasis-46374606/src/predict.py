import argparse
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import re
import csv

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from modules import UNet


def load_ckpt(ckpt_path: Path):
    """
    Load a training checkpoint containing {'cfg', 'model_state'}.
    """
    data = torch.load(ckpt_path, map_location="cpu")
    cfg = data.get("cfg", {})
    state = data["model_state"]
    return cfg, state


def parse_image_size(v):
    """
    Normalize image_size to (H, W). Accept int or [H, W].
    """
    if isinstance(v, int):
        return (v, v)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return (int(v[0]), int(v[1]))
    return (256, 256)


def select_device_auto() -> torch.device:
    """
    Prefer CUDA -> MPS -> CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def list_images(path: Path):
    """
    List png/jpg/jpeg/tif/bmp. If file -> [file].
    """
    if path.is_file():
        return [path]
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in exts])


def preprocess_gray(img_path: Path, image_size=(256, 256), normalize: str = "none"):
    """
    Read grayscale -> resize -> normalize -> return [1,1,H,W] float tensor.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.resize(img, (image_size[1], image_size[0]), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32)
    if normalize == "zscore":
        m, s = img.mean(), img.std() + 1e-6
        img = (img - m) / s
    elif normalize == "minmax":
        mn, mx = img.min(), img.max()
        if mx > mn:
            img = (img - mn) / (mx - mn)
    img = np.expand_dims(img, 0)
    return torch.from_numpy(img).unsqueeze(0)


def save_mask(mask: np.ndarray, save_path: Path):
    """
    Save integer label map as 8-bit PNG.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), mask.astype(np.uint8))


# Visualisation helper
CLASS_COLORS = np.array([
    [0, 0, 0],        # 0: background
    [60, 60, 220],    # 1: red-ish (BGR)
    [225, 105, 65],   # 2: blue-ish
    [0, 215, 255],    # 3: yellow-ish
], dtype=np.uint8)

def colorize_mask_discrete(mask: np.ndarray) -> np.ndarray:
    """
    Colorize integer labels with a fixed palette.
    """
    n = len(CLASS_COLORS)
    idx = mask.copy()
    idx[idx >= n] = (idx[idx >= n] % n)
    return CLASS_COLORS[idx]

def make_overlay(gray: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Blend grayscale with colored mask (for quick preview).
    """
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    color = colorize_mask_discrete(mask)
    return cv2.addWeighted(gray3, 1.0 - alpha, color, alpha, 0)

# Map common OASIS mask values to 0..3 indices
def normalize_gt_to_indices(arr: np.ndarray) -> np.ndarray:
    """
    Map GT grayscale values to class indices:
      {0,63,126,189} -> {0,1,2,3}
      {0,85,170,255} -> {0,1,2,3}
      already 0..3   -> keep
      else            -> auto map sorted uniques (0 stays 0)
    """
    a = arr.astype(np.int32)
    uniq = set(np.unique(a).tolist())
    if {63,126,189}.issubset(uniq):
        table = {0:0, 63:1, 126:2, 189:3}
    elif {85,170,255}.issubset(uniq):
        table = {0:0, 85:1, 170:2, 255:3}
    elif a.max() <= 3:
        return a.astype(np.uint8)
    else:
        nz = sorted([u for u in uniq if u != 0])
        table = {0:0};  [table.setdefault(u, i+1) for i, u in enumerate(nz)]
    out = np.zeros_like(a, dtype=np.uint8)
    for src, dst in table.items():
        out[a == src] = np.uint8(dst)
    return out

# Panel figure (Input | [GT] | Pred)
N_PANEL_ROWS = 5

def panel_discrete_cmap(n: int):
    """
    Discrete colormap for [0..n-1].
    """
    base = np.array([
        [0, 0, 0], [255, 255, 255], [160, 160, 160], [255, 0, 0],
        [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255],
    ], dtype=np.float32) / 255.0
    if n <= len(base):
        return ListedColormap(base[:n])
    reps = int(np.ceil(n / len(base)))
    return ListedColormap(np.vstack([base] * reps)[:n])

def panel_plot_summary(samples: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]], save_path: Path):
    """
    Save a panel figure showing a few rows of: Input | (GT) | Pred.
    """
    if len(samples) == 0:
        return
    any_gt = any(s[1] is not None for s in samples)
    ncols = 3 if any_gt else 2

    max_label = 0
    for _, gt, pred in samples:
        max_label = max(max_label, int(pred.max()))
        if gt is not None:
            max_label = max(max_label, int(gt.max()))
    cmap = panel_discrete_cmap(max_label + 1)

    fig, axes = plt.subplots(nrows=len(samples), ncols=ncols, figsize=(3.6*ncols, 3.6*len(samples)), squeeze=False)
    titles = ["Input Image"] + (["Ground Truth"] if any_gt else []) + ["Predicted Mask"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=12, pad=8)

    for i, (raw, gt, pred) in enumerate(samples):
        axes[i, 0].imshow(raw, cmap="gray", vmin=0, vmax=255); axes[i, 0].axis("off")
        col_shift = 0
        if any_gt:
            col_shift = 1
            if gt is not None:
                axes[i, 1].imshow(gt, cmap=cmap, vmin=0, vmax=max_label)
            else:
                axes[i, 1].imshow(np.zeros_like(raw), cmap="gray")
                axes[i, 1].text(0.5, 0.5, "GT N/A", ha="center", va="center", fontsize=10, color="w",
                                transform=axes[i, 1].transAxes)
            axes[i, 1].axis("off")
        axes[i, 0 + col_shift + 1].imshow(pred, cmap=cmap, vmin=0, vmax=max_label); axes[i, 0 + col_shift + 1].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

# Try to resolve a GT path from input name (supports .nii.png; prefers *mask*)
def panel_try_resolve_gt(img_path: Path, gt_dir: Optional[Path], size_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    From an input like seg_441_slice_0.nii.png, locate GT in gt_dir using common patterns.
    Returns a remapped 0..3 uint8 mask or None if not found.
    """
    if gt_dir is None or not Path(gt_dir).exists():
        return None
    m = re.search(r'(?:seg|case)_(\d+)_slice_(\d+)', img_path.name.lower())
    if not m:
        return None
    sid, sl = m.group(1), m.group(2)

    candidates = [
        # explicit mask names
        f"case_{sid}_slice_{sl}.nii_mask.png",
        f"seg_{sid}_slice_{sl}.nii_mask.png",
        f"case_{sid}_slice_{sl}_mask.png",
        f"seg_{sid}_slice_{sl}_mask.png",
        # plain files (most OASIS GT are .nii.png)
        f"seg_{sid}_slice_{sl}.nii.png",
        f"case_{sid}_slice_{sl}.nii.png",
        # fallbacks derived from input stem
        f"{img_path.stem}_mask.png",
        f"{img_path.stem.replace('.nii','')}_mask.png",
    ]
    for c in candidates:
        p = Path(gt_dir) / c
        if p.exists() and ("mask_color" not in p.name.lower()) and ("overlay" not in p.name.lower()):
            mimg = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if mimg is not None:
                mimg = normalize_gt_to_indices(mimg)
                H, W = size_hw
                mimg = cv2.resize(mimg, (W, H), interpolation=cv2.INTER_NEAREST)
                return mimg.astype(np.uint8)

    # fuzzy: prefer *mask*, then any *.nii.png
    for pat in [f"*{sid}_slice_{sl}*mask*.png", f"*{sid}_slice_{sl}*.nii.png"]:
        for p in Path(gt_dir).glob(pat):
            pl = p.name.lower()
            if "mask_color" in pl or "overlay" in pl:
                continue
            mimg = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if mimg is not None:
                mimg = normalize_gt_to_indices(mimg)
                H, W = size_hw
                mimg = cv2.resize(mimg, (W, H), interpolation=cv2.INTER_NEAREST)
                return mimg.astype(np.uint8)

    return None

# Metrices
def dice_from_pairs(pairs: List[Tuple[np.ndarray, np.ndarray]], num_classes: int):
    """
    Dataset-level per-class Dice over (pred, gt) pairs.
    """
    eps = 1e-6
    inter = np.zeros(num_classes, dtype=np.float64)
    size_p = np.zeros(num_classes, dtype=np.float64)
    size_g = np.zeros(num_classes, dtype=np.float64)
    for pred, gt in pairs:
        for k in range(num_classes):
            p = (pred == k)
            g = (gt == k)
            inter[k] += np.logical_and(p, g).sum()
            size_p[k] += p.sum()
            size_g[k] += g.sum()
    dice = []
    for k in range(num_classes):
        denom = size_p[k] + size_g[k]
        dice.append(float(2.0 * inter[k] / (denom + eps)) if denom > 0 else float("nan"))
    valid = [d for d in dice if not np.isnan(d)]
    mean_dice = float(np.mean(valid)) if len(valid) else float("nan")
    min_dice  = float(np.min(valid))  if len(valid) else float("nan")
    return dice, mean_dice, min_dice


def write_metrics_csv(save_dir: Path, per_class: List[float], mean_dice: float, min_dice: float):
    """
    Save metrics to CSV; if locked (e.g., open in Excel), write to a timestamped fallback.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    out_csv = save_dir / "metrics.csv"

    def _write(to_path: Path):
        with open(to_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            for k, d in enumerate(per_class):
                w.writerow([f"class_{k}_dice", "nan" if np.isnan(d) else f"{d:.6f}"])
            w.writerow(["mean_dice", f"{mean_dice:.6f}"])
            w.writerow(["min_dice",  f"{min_dice:.6f}"])

    try:
        if out_csv.exists() and out_csv.is_dir():
            raise PermissionError("metrics.csv exists as a directory")
        _write(out_csv)
        print(f"[eval] metrics saved to: {out_csv.resolve()}")
    except PermissionError as e:
        from datetime import datetime
        alt = save_dir / f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        try:
            _write(alt)
            print(f"[eval] metrics locked or not writable ({e}). Wrote: {alt.resolve()}")
        except Exception as ee:
            print(f"[eval] failed to write metrics fallback: {ee}")
    except Exception as e:
        print(f"[eval] failed to write metrics.csv: {e}")


def main():
    parser = argparse.ArgumentParser(description="UNet inference + offline Dice evaluation.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to a checkpoint (*.ckpt) saved by train.py.")
    parser.add_argument("--input", type=str, required=True, help="Image file or directory.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save masks/overlays/panel/metrics.")
    parser.add_argument("--overlay", action="store_true", help="Also save colored overlays.")
    args = parser.parse_args()

    # Load checkpoint & read config bits
    cfg, state = load_ckpt(Path(args.ckpt))
    mcfg = cfg.get("model", {})
    dcfg = cfg.get("data", {})
    H, W = parse_image_size(dcfg.get("image_size", 256))
    normalize = dcfg.get("normalize", "none")

    # Model
    device = select_device_auto()
    model = UNet(
        input_channel=mcfg.get("in_channels", 1),
        num_class=mcfg.get("num_classes", 4),
        base_channel=mcfg.get("base_channels", 32),
        norm=mcfg.get("norm", "batch"),
        dropout=mcfg.get("dropout", 0.0),
        deep_supervision=mcfg.get("deep_supervision", False),
        attn=mcfg.get("attn", "none"),
    ).to(device)
    model.load_state_dict(state)
    model.eval()

    # Inputs
    src = Path(args.input)
    files = list_images(src)
    assert len(files) > 0, f"No input images found under: {src}"

    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve GT directory (next to --input).
    gt_dir = Path(args.input).with_name("keras_png_slices_seg_test")
    if (not gt_dir.exists()):
        for nm in ["keras_png_slices_test_masks", "masks", "labels", "gt"]:
            cand = Path(args.input).with_name(nm)
            if cand.exists():
                gt_dir = cand; break
    print(f"[eval] using GT dir: {gt_dir}" if gt_dir and gt_dir.exists() else "[eval] GT dir not found")

    # Buffers for panel & evaluation
    panel_samples: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]] = []
    eval_pairs:   List[Tuple[np.ndarray, np.ndarray]] = []

    with torch.no_grad():
        for img_path in files:
            # Preprocess -> [1,1,H,W]
            x = preprocess_gray(img_path, image_size=(H, W), normalize=normalize).to(device)

            # Forward -> logits -> hard labels
            logits = model(x)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            pred = torch.softmax(logits, dim=1).argmax(1)  # [1,H,W]
            mask_np = pred[0].cpu().numpy().astype(np.uint8)

            # Save raw mask & colored mask
            save_mask(mask_np, out_dir / f"{img_path.stem}_mask.png")
            color_pred = cv2.applyColorMap((mask_np * 60) % 255, cv2.COLORMAP_JET)
            cv2.imwrite(str(out_dir / f"{img_path.stem}_mask_color.png"), color_pred)

            # Resolve GT (if available) for Dice
            gt_mask = panel_try_resolve_gt(img_path, gt_dir, (H, W)) if (gt_dir and gt_dir.exists()) else None
            if gt_mask is not None:
                eval_pairs.append((mask_np, gt_mask))

            # Collect rows for the summary panel
            if len(panel_samples) < max(1, N_PANEL_ROWS):
                raw_small = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw_small = cv2.resize(raw_small, (W, H), interpolation=cv2.INTER_LINEAR)
                panel_samples.append((raw_small, gt_mask, mask_np))

            # Optional overlay
            if args.overlay:
                raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
                ov = make_overlay(raw, mask_np)
                cv2.imwrite(str(out_dir / f"{img_path.stem}_overlay.png"), ov)

    print(f"Saved outputs to: {out_dir.resolve()}")

    # Save the summary panel
    panel_path = out_dir / "summary_panel.png"
    panel_plot_summary(panel_samples, panel_path)
    print(f"Summary panel saved to: {panel_path.resolve()}")

    # Offline Dice evaluation (if GT matched)
    num_classes = int(mcfg.get("num_classes", 4))
    if len(eval_pairs) > 0:
        per_class, mean_dice, min_dice = dice_from_pairs(eval_pairs, num_classes)
        pretty = ", ".join([f"c{k}={('nan' if np.isnan(d) else f'{d:.4f}')}" for k, d in enumerate(per_class)])
        print(f"[eval] per-class dice: {pretty}")
        print(f"[eval] mean_dice={mean_dice:.4f}  min_dice={min_dice:.4f}")
        write_metrics_csv(out_dir, per_class, mean_dice, min_dice)
    else:
        print("[eval] No GT matched; skip Dice evaluation. (Check GT dir & filenames)")

if __name__ == "__main__":
    main()
