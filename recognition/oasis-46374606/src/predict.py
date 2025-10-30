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


def make_overlay(gray: np.ndarray, mask: np.ndarray):
    """
    Produce a simple color overlay for qualitative inspection.
    - gray: uint8 grayscale image [H, W]
    - mask: integer labels [H, W]
    """
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    color = cv2.applyColorMap((mask * 60) % 255, cv2.COLORMAP_JET)
    out = (0.6 * gray3 + 0.4 * color).astype(np.uint8)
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
    Build a filename-stem -> path index for ground-truth masks.
    Matching is done by filename stem (e.g., 'case001.png' -> 'case001').
    """
    if gt_dir is None:
        return {}
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    index = {}
    for p in gt_dir.rglob("*"):
        if p.suffix.lower() in exts:
            index[p.stem] = p
    return index

def panel_load_gt_mask(stem: str, gt_index: Dict[str, Path], size_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Load a GT mask by stem and resize to (H, W) with nearest interpolation.
    Return None if not found.
    """
    if stem not in gt_index:
        return None
    m = cv2.imread(str(gt_index[stem]), cv2.IMREAD_GRAYSCALE)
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
# ======== END PANEL HELPERS ========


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

    # Build GT index automatically (best-effort) and a buffer for panel rows
    # gt_dir = Path("/OASIS/keras_png_slices_test_masks")
    gt_dir = panel_build_gt_index_from_cfg(dcfg, Path(args.input))
    gt_index = panel_build_gt_index(gt_dir)
    panel_samples: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]] = []
    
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
                        
            # Collect up to N_PANEL_ROWS samples for the final summary panel
            if len(panel_samples) < max(1, N_PANEL_ROWS):
                raw_small = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw_small = cv2.resize(raw_small, (W, H), interpolation=cv2.INTER_LINEAR)
                gt_mask = panel_load_gt_mask(img_path.stem, gt_index, (H, W)) if gt_index else None
                panel_samples.append((raw_small, gt_mask, mask_np))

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
