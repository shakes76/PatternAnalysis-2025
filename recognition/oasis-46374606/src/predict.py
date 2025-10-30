import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import cv2
import numpy as np
import torch
import yaml
from modules import UNet
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import re
import csv

# --- NIfTI support ---
try:
    import nibabel as nib
except Exception:
    nib = None

def load_ckpt(ckpt_path: Path):
    """
    Load a checkpoint that contains both 'cfg' and 'model_state'.
    """
    data = torch.load(ckpt_path, map_location="cpu")
    cfg = data.get("cfg", {})
    state = data["model_state"]
    return cfg, state


def parse_image_size(v):
    """
    Normalize image_size to (H, W).
    Accepts int or [H, W]/(H, W). Defaults to (256, 256) if unspecified.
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
    Return a list of image files (supports png/jpg/jpeg/tif/tiff/bmp).
    If 'path' is a file, returns [path].
    """
    if path.is_file():
        return [path]
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in exts])


def preprocess_gray(img_path: Path, image_size=(256, 256), normalize: str = "none"):
    """
    Load a single-channel image, resize, normalize, and return a batched tensor [1, 1, H, W].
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
    Save an integer label map as an 8-bit PNG.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), mask.astype(np.uint8))


# Fixed class colors: background + three classes (BGR, OpenCV format)
CLASS_COLORS = np.array([
    [0, 0, 0],        # 0: background - black
    [60, 60, 220],    # 1: red (BGR: (220,60,60) -> looks red)
    [225, 105, 65],   # 2: blue-ish
    [0, 215, 255],    # 3: yellow-ish
], dtype=np.uint8)

def colorize_mask_discrete(mask: np.ndarray) -> np.ndarray:
    """
    Convert an integer label map [H,W] into a color image [H,W,3] using fixed colors.
    Safe for any small number of classes; if your classes > len(CLASS_COLORS)-1,
    colors will repeat (you can expand the palette).
    """
    n = len(CLASS_COLORS)
    idx = mask.copy()
    idx[idx >= n] = (idx[idx >= n] % n)  # avoid out-of-range
    return CLASS_COLORS[idx]

def make_overlay(gray: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Blend the grayscale image with a discrete-colored mask using fixed class colors.
    """
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    color = colorize_mask_discrete(mask)
    out = cv2.addWeighted(gray3, 1.0 - alpha, color, alpha, 0)
    return out

def normalize_gt_to_indices(arr: np.ndarray) -> np.ndarray:
    """
    Map common OASIS GT values to class indices 0..3.
    Known patterns:
      - {0, 63, 126, 189} -> {0,1,2,3}
      - {0, 85, 170, 255} -> {0,1,2,3}
      - Already {0,1,2,3} -> keep
      - Otherwise: auto-map sorted unique (excluding 0) to 1..K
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
        nonzero = sorted([u for u in uniq if u != 0])
        table = {0:0}
        for i,u in enumerate(nonzero, start=1):
            table[u] = i

    out = np.zeros_like(a, dtype=np.uint8)
    for src, dst in table.items():
        out[a == src] = np.uint8(dst)
    return out


# ======== PANEL HELPERS========
# This helper function is use to create a combine image panel contains the output image
# This helper function is implemented by AI assisted.
# AI Used: Chatgpt v5.0

N_PANEL_ROWS = 5  # how many rows to show in the summary panel

def panel_discrete_cmap(n: int):
    """
    Build a discrete colormap for up to n classes.
    """
    base = np.array([
        [0, 0, 0],        # 0: background - black
        [255, 255, 255],  # 1: white
        [160, 160, 160],  # 2: gray
        [255, 0, 0],      # 3: red
        [0, 255, 0],      # 4: green
        [0, 0, 255],      # 5: blue
        [255, 255, 0],    # 6: yellow
        [255, 0, 255],    # 7: magenta
        [0, 255, 255],    # 8: cyan
    ], dtype=np.float32) / 255.0
    if n <= len(base):
        return ListedColormap(base[:n])
    reps = int(np.ceil(n / len(base)))
    tiled = np.vstack([base] * reps)[:n]
    return ListedColormap(tiled)

def panel_build_gt_index_from_cfg(dcfg: dict, input_path: Path):
    """
    Try to guess a ground-truth (mask) directory automatically:
    1) Prefer data.root + data.val_masks (if exists)
    2) Else data.root + data.train_masks (if exists)
    3) Else try siblings of the input folder: 'msk', 'masks', 'mask', 'labels', 'gt'
    Return a Path if found; otherwise None.
    """
    def _mk(p):
        if p is None: return None
        P = Path(p)
        root = dcfg.get("root", None)
        if root and not P.is_absolute():
            P = Path(root) / P
        return P

    # candidates from config
    cand = []
    cand.append(_mk(dcfg.get("val_masks", None)))
    cand.append(_mk(dcfg.get("train_masks", None)))

    # heuristic from input folder
    ip = Path(input_path)
    if ip.is_dir():
        parent = ip
        names = ["msk", "masks", "mask", "labels", "gt"]
        # sibling dirs
        for nm in names:
            cand.append(parent.with_name(nm))
        # replace common image-dir names
        lower = parent.name.lower()
        if "img" in lower:
            cand.append(parent.with_name(lower.replace("img", "msk")))
            cand.append(parent.with_name(lower.replace("img", "masks")))
        if "image" in lower:
            cand.append(parent.with_name(lower.replace("image", "masks")))

    for c in cand:
        if c is not None and Path(c).exists():
            return Path(c)
    return None

def panel_build_gt_index(gt_dir: Optional[Path]) -> Dict[str, Path]:
    """
    Build a robust index: key -> path
    key is parsed from name by regex (subject+slice), supports 'seg_' or 'case_' prefixes.
    Prefer files whose name contains 'mask' over 'mask_color' or 'overlay'.
    """
    if gt_dir is None:
        return {}
    idx: Dict[str, Tuple[int, Path]] = {}  # key -> (priority, path)

    def key_from_name(name: str) -> Optional[str]:
        # match seg_457_slice_16 ... or case_457_slice_16 ...
        m = re.search(r'(?:seg|case)_(\d+)_slice_(\d+)', name)
        if not m:
            return None
        return f"{m.group(1)}_{m.group(2)}"  # e.g., "457_16"

    for p in gt_dir.rglob("*"):
        k = key_from_name(p.name.lower())
        if not k:
            continue
        nm = p.name.lower()
        # priority: mask(2) > mask_color(1) > overlay(0) > others(1)
        pr = 2 if "mask" in nm and "mask_color" not in nm else (0 if "overlay" in nm else 1)
        if k not in idx or pr > idx[k][0]:
            idx[k] = (pr, p)

    # strip priorities
    return {k: v for k, (pr, v) in idx.items()}


def panel_load_gt_mask(stem_or_key: str, gt_index: Dict[str, Path], size_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Load GT by normalized key 'subject_slice' (e.g., '457_16').
    If reading fails and file has no suffix, try '<file>.png'.
    """
    # accept both 'seg_457_slice_16.nii.png' stems and normalized keys
    def key_from_any(s: str) -> Optional[str]:
        s = s.lower()
        m = re.search(r'(?:seg|case)_(\d+)_slice_(\d+)', s)
        if m:
            return f"{m.group(1)}_{m.group(2)}"
        # already normalized form?
        m2 = re.match(r'(\d+)_\d+', s)
        return s if m2 else None

    k = key_from_any(stem_or_key)
    if k is None or k not in gt_index:
        return None

    p = gt_index[k]
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None and p.suffix == "" and p.with_suffix(".png").exists():
        m = cv2.imread(str(p.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    H, W = size_hw
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m.astype(np.uint8)


def panel_plot_summary(samples: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]], save_path: Path):
    """
    Create a multi-row panel like:
    [Input Image | Ground Truth | Predicted Mask]
    If no GT is available for any row, the GT column is omitted.
    - samples: list of (raw_gray_uint8, gt_mask_uint8_or_None, pred_mask_uint8)
    """
    if len(samples) == 0:
        return

    any_gt = any(s[1] is not None for s in samples)
    ncols = 3 if any_gt else 2

    # Select a discrete colormap range
    max_label = 0
    for _, gt, pred in samples:
        max_label = max(max_label, int(pred.max()))
        if gt is not None:
            max_label = max(max_label, int(gt.max()))
    cmap = panel_discrete_cmap(max_label + 1)

    fig, axes = plt.subplots(
        nrows=len(samples), ncols=ncols,
        figsize=(3.6 * ncols, 3.6 * len(samples)),
        squeeze=False
    )

    # Titles on the first row
    titles = ["Input Image"]
    if any_gt: titles.append("Ground Truth")
    titles.append("Predicted Mask")
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=12, pad=8)

    for i, (raw, gt, pred) in enumerate(samples):
        # Input
        axes[i, 0].imshow(raw, cmap="gray", vmin=0, vmax=255)
        axes[i, 0].axis("off")

        # GT (if any)
        col_shift = 0
        if any_gt:
            col_shift = 1
            if gt is not None:
                axes[i, 1].imshow(gt, cmap=cmap, vmin=0, vmax=max_label)
                axes[i, 1].axis("off")
            else:
                axes[i, 1].imshow(np.zeros_like(raw), cmap="gray")
                axes[i, 1].axis("off")
                axes[i, 1].text(0.5, 0.5, "GT N/A", ha="center", va="center",
                                fontsize=10, color="w", transform=axes[i, 1].transAxes)

        # Prediction
        axes[i, 0 + col_shift + 1].imshow(pred, cmap=cmap, vmin=0, vmax=max_label)
        axes[i, 0 + col_shift + 1].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

def panel_try_resolve_gt(img_path: Path, gt_dir: Optional[Path], size_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Resolve a GT mask for a given input image by subject+slice.
    Robust to 'seg_' vs 'case_', PNG vs NIfTI, with or without '_mask'.
    Prefers '*mask*' if both exist. ALSO supports '.nii.png'.
    """
    if gt_dir is None or not Path(gt_dir).exists():
        return None

    name = img_path.name.lower()
    # Parse subject & slice from input, e.g. seg_441_slice_0.nii.png
    m = re.search(r'(?:seg|case)_(\d+)_slice_(\d+)', name)
    if not m:
        return None
    sid, sl = m.group(1), m.group(2)

    # Candidate filenames (priority: explicit mask > plain png/nii)
    candidates = [
        # explicit mask names
        f"case_{sid}_slice_{sl}.nii_mask.png",
        f"case_{sid}_slice_{sl}.nii_mask",
        f"seg_{sid}_slice_{sl}.nii_mask.png",
        f"seg_{sid}_slice_{sl}.nii_mask",
        f"case_{sid}_slice_{sl}_mask.png",
        f"seg_{sid}_slice_{sl}_mask.png",

        # plain files (your actual case often is .nii.png)
        f"seg_{sid}_slice_{sl}.nii.png",
        f"case_{sid}_slice_{sl}.nii.png",
        f"seg_{sid}_slice_{sl}.nii",
        f"seg_{sid}_slice_{sl}.nii.gz",
        f"case_{sid}_slice_{sl}.nii",
        f"case_{sid}_slice_{sl}.nii.gz",

        # fallbacks derived from the input name
        f"{img_path.stem}_mask.png",
        f"{img_path.stem.replace('.nii','')}_mask.png",
    ]

    # --- exact candidates ---
    for c in candidates:
        p = Path(gt_dir) / c
        if p.exists() and ("mask_color" not in p.name.lower()) and ("overlay" not in p.name.lower()):
            # read as grayscale image (PNG/JPG) or NIfTI if needed
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
                mimg = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            else:
                mimg = None
            if mimg is None and p.suffix == "" and p.with_suffix(".png").exists():
                mimg = cv2.imread(str(p.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)

            # normalize GT values to indices 0..3
            if mimg is not None:
                mimg = normalize_gt_to_indices(mimg)   # ★ 映射在这里
                H, W = size_hw
                mimg = cv2.resize(mimg, (W, H), interpolation=cv2.INTER_NEAREST)
                # print(f"[eval] matched GT (exact): {p.name}")  # 可选调试
                return mimg.astype(np.uint8)

    # --- fuzzy search (prefer *mask*, then any .nii.png/.png) ---
    fuzzy_patterns = [
        f"*{sid}_slice_{sl}*mask*.png",
        f"*{sid}_slice_{sl}*mask*",
        f"*{sid}_slice_{sl}*.nii.png",
        f"*{sid}_slice_{sl}*.png",
    ]
    for pat in fuzzy_patterns:
        for p in Path(gt_dir).glob(pat):
            pl = p.name.lower()
            if "mask_color" in pl or "overlay" in pl:
                continue
            mimg = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if mimg is not None:
                mimg = normalize_gt_to_indices(mimg)   # ★ 映射在这里
                H, W = size_hw
                mimg = cv2.resize(mimg, (W, H), interpolation=cv2.INTER_NEAREST)
                # print(f"[eval] matched GT (fuzzy): {p.name}")  # 可选调试
                return mimg.astype(np.uint8)

    return None



# ======== END PANEL HELPERS ========
def _read_label_any(p: Path) -> Optional[np.ndarray]:
    """
    Read a label file from either image formats (png/jpg/...) or NIfTI (.nii/.nii.gz).
    Returns a 2D integer array or None if failed.
    """
    suf = p.suffix.lower()
    if suf in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            return None
        return arr.astype(np.int64)

    # NIfTI
    if suf in {".nii"} or p.name.lower().endswith(".nii.gz"):
        if nib is None:
            raise RuntimeError(
                f"Found NIfTI mask '{p.name}' but nibabel is not installed. "
                f"Please run: pip install nibabel"
            )
        img = nib.load(str(p))
        arr = np.asanyarray(img.get_fdata())
        # squeeze to 2D if possible
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            # if 3D, choose first slice; OASIS slice files are usually 2D already
            arr = arr[..., 0] if arr.ndim == 3 else np.squeeze(arr)
        return arr.astype(np.int64)

    return None

def dice_from_pairs(pairs: List[Tuple[np.ndarray, np.ndarray]], num_classes: int):
    """
    Compute dataset-level per-class Dice from (pred, gt) pairs.
    Return: per_class(list), mean_dice(float), min_dice(float). NaN if a class never appears.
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
        if denom <= 0:
            dice.append(np.nan)
        else:
            dice.append(float(2.0 * inter[k] / (denom + eps)))
    valid = [d for d in dice if not np.isnan(d)]
    mean_dice = float(np.mean(valid)) if len(valid) else float("nan")
    min_dice  = float(np.min(valid))  if len(valid) else float("nan")
    return dice, mean_dice, min_dice

def write_metrics_csv(save_dir: Path, per_class: List[float], mean_dice: float, min_dice: float):
    """
    Save metrics to CSV: class_k,dice  + overall mean/min.
    If 'metrics.csv' is locked (e.g., opened in Excel) or not writable,
    fall back to a timestamped file to avoid crashing.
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
        # Guard against the rare case that 'metrics.csv' is actually a folder.
        if out_csv.exists() and out_csv.is_dir():
            raise PermissionError("metrics.csv exists as a directory")

        _write(out_csv)
        print(f"[eval] metrics saved to: {out_csv.resolve()}")

    except PermissionError as e:
        # Fallback to a timestamped file (common when Excel has the file open)
        from datetime import datetime
        alt = save_dir / f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        try:
            _write(alt)
            print(f"[eval] metrics were locked or not writable ({e}). Wrote to: {alt.resolve()}")
        except Exception as ee:
            print(f"[eval] failed to write metrics fallback ({ee}). Please close any app using CSV and retry.")
    except Exception as e:
        print(f"[eval] failed to write metrics.csv ({e}).")




def main():
    parser = argparse.ArgumentParser(description="UNet inference using a training checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to a checkpoint (*.ckpt) saved by train.py.")
    parser.add_argument("--input", type=str, required=True, help="Path to an image file or a directory of images.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save outputs (masks/overlays).")
    parser.add_argument("--overlay", action="store_true", help="Also save color overlays for quick inspection.")
    args = parser.parse_args()

    # Load checkpoint
    cfg, state = load_ckpt(Path(args.ckpt))
    mcfg = cfg.get("model", {})
    dcfg = cfg.get("data", {})
    H, W = parse_image_size(dcfg.get("image_size", 256))
    normalize = dcfg.get("normalize", "none")

    # Build model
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

    # Gather files
    src = Path(args.input)
    files = list_images(src)
    assert len(files) > 0, f"No input images found under: {src}"

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build/resolve GT dir (best-effort)
    gt_dir = Path(args.input).with_name("keras_png_slices_seg_test")
    print(f"[eval] using GT dir: {gt_dir}")
    
    if (gt_dir is None) or (not gt_dir.exists()):
        # Try common OASIS names next to the input folder
        for nm in ["keras_png_slices_seg_test", "keras_png_slices_test_masks", "masks", "labels", "gt"]:
            cand = Path(args.input).with_name(nm)
            if cand.exists():
                gt_dir = cand
                break
    
    print(f"[eval] using GT dir: {gt_dir}" if gt_dir else "[eval] GT dir not found")
    gt_index = panel_build_gt_index(gt_dir)  # may be unused but harmless
    panel_samples: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]] = []
    eval_pairs: List[Tuple[np.ndarray, np.ndarray]] = []

    with torch.no_grad():
        for img_path in files:
            # Preprocess -> [1, 1, H, W]
            x = preprocess_gray(img_path, image_size=(H, W), normalize=normalize).to(device)

            # Forward -> logits -> argmax label map
            logits = model(x)   # [1, C, H, W]
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            pred = torch.softmax(logits, dim=1).argmax(1)  # [1, H, W]
            mask_np = pred[0].cpu().numpy().astype(np.uint8)

            # Save mask
            save_mask(mask_np, out_dir / f"{img_path.stem}_mask.png")
            
            # Also save a colorized mask for easier viewing (does not replace the raw label map)
            color_pred = cv2.applyColorMap((mask_np * 60) % 255, cv2.COLORMAP_JET)
            cv2.imwrite(str(out_dir / f"{img_path.stem}_mask_color.png"), color_pred)

            # ---- GT matching (robust by subject+slice) ----
            gt_mask_for_eval = panel_try_resolve_gt(img_path, gt_dir, (H, W))       # <<< CHANGED: use robust resolver
            if gt_mask_for_eval is not None:
                eval_pairs.append((mask_np, gt_mask_for_eval))

            # Collect up to N_PANEL_ROWS for the summary panel
            if len(panel_samples) < max(1, N_PANEL_ROWS):
                raw_small = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw_small = cv2.resize(raw_small, (W, H), interpolation=cv2.INTER_LINEAR)
                panel_samples.append((raw_small, gt_mask_for_eval, mask_np))
            
            # Overlay (Optional)
            if args.overlay:
                raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
                ov = make_overlay(raw, mask_np)
                cv2.imwrite(str(out_dir / f"{img_path.stem}_overlay.png"), ov)

    print(f"Saved outputs to: {out_dir.resolve()}")
    
    # Write the final summary panel automatically (no extra args required)
    panel_path = out_dir / "summary_panel.png"
    panel_plot_summary(panel_samples, panel_path)
    print(f"Summary panel saved to: {panel_path.resolve()}")
    
    num_classes = int(mcfg.get("num_classes", 4))
    if len(eval_pairs) > 0:
        per_class, mean_dice, min_dice = dice_from_pairs(eval_pairs, num_classes)
        pretty = ", ".join([f"c{k}={('nan' if np.isnan(d) else f'{d:.4f}')}" for k, d in enumerate(per_class)])
        print(f"[eval] per-class dice: {pretty}")
        print(f"[eval] mean_dice={mean_dice:.4f}  min_dice={min_dice:.4f}")
        write_metrics_csv(out_dir, per_class, mean_dice, min_dice)
    else:
        print("[eval] No GT matched; skip Dice evaluation. (Make sure GT dir and names align)")
    
    if hasattr(args, "self_check") and args.self_check:
        with torch.no_grad():
            x = preprocess_gray(files[0], image_size=(H, W), normalize=normalize).to(device)
            logits = model(x)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            print(f"[predict-self-check] x={tuple(x.shape)} logits={tuple(logits.shape)}")
    return


if __name__ == "__main__":
    main()
