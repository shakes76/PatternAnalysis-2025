import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, List
import cv2
import numpy as np
import torch
import yaml
from modules import UNet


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


def main():
    parser = argparse.ArgumentParser(description="UNet inference using a training checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to a checkpoint (*.ckpt) saved by train.py.")
    parser.add_argument("--input", type=str, required=True, help="Path to an image file or a directory of images.")
    parser.add_argument("--output", type=str, required=True, help="Directory to save outputs (masks/overlays).")
    parser.add_argument("--overlay", action="store_true", help="Also save color overlays for quick inspection.")
    parser.add_argument("--self-check", action="store_true", help="Run a single-image forward check and exit.")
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

            # Overlay (Optional)
            if args.overlay:
                raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
                ov = make_overlay(raw, mask_np)
                cv2.imwrite(str(out_dir / f"{img_path.stem}_overlay.png"), ov)

    print(f"Saved outputs to: {out_dir.resolve()}")
    
    if args.self_check:
        with torch.no_grad():
            x = preprocess_gray(files[0], image_size=(H, W), normalize=normalize).to(device)
            logits = model(x)
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            print(f"[predict-self-check] x={tuple(x.shape)} logits={tuple(logits.shape)}")
    return


if __name__ == "__main__":
    main()
