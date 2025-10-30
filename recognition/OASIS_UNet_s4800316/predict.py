"""Inference script for UNet on the OASIS test split.

Loads the best checkpoint, computes Dice statistics over the test set,
and saves 3-5 side-by-side visualizations (input, ground-truth, prediction).
"""

import os
from typing import Tuple, List

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from modules import UNet
from dataset import get_dataloaders


# --- Constants (hardcoded) ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = "./outputs/best_model.pth"
THRESHOLD = 0.5
# Number of examples to visualize (3–5 as requested)
NUM_SAMPLES_TO_SHOW = 5


@torch.no_grad()
def dice_coeff(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute mean Dice over a batch after binarization.

    Args:
        pred: Model probabilities `(B, 1, H, W)` in [0, 1].
        target: Binary masks `(B, 1, H, W)` in {0, 1}.
        threshold: Decision threshold used to binarize `pred`.

    Returns:
        Scalar mean Dice coefficient across the batch.
    """
    pred_bin = (pred >= threshold).float()
    target = target.float()
    smooth = 1.0
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean().item()

@torch.no_grad()
def dice_per_sample(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Compute per-sample Dice as a vector.

    Returns a 1D tensor of length `batch_size` with each sample's Dice.
    """
    pred_bin = (pred >= threshold).float()
    target = target.float()
    smooth = 1.0
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice

def visualize_samples(images, masks, preds, num: int = 3, save_dir: str | None = None) -> List[str]:
    """Save or show side-by-side visualization for a few samples.

    Args:
        images: Tensor `(N, 1, H, W)` with input images.
        masks: Tensor `(N, 1, H, W)` with ground-truth masks.
        preds: Tensor `(N, 1, H, W)` with predicted probabilities.
        num: Number of samples to visualize (max N).
        save_dir: If provided, saves figures to this directory; otherwise shows.

    Returns:
        List of saved file paths (empty if `save_dir` is None).
    """
    import numpy as np
    paths: List[str] = []
    n = min(num, images.size(0))
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    for i in range(n):
        img = images[i, 0].detach().cpu().numpy()
        msk = masks[i, 0].detach().cpu().numpy()
        prd = preds[i, 0].detach().cpu().numpy()

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(img, cmap="gray")
        axs[0].set_title("Original Input")
        axs[0].axis("off")

        axs[1].imshow(msk, cmap="gray")
        axs[1].set_title("Ground Truth Mask")
        axs[1].axis("off")

        axs[2].imshow((prd >= THRESHOLD).astype(np.float32), cmap="gray")
        axs[2].set_title(f"Predicted Mask (t={THRESHOLD})")
        axs[2].axis("off")

        plt.tight_layout()

        if save_dir is not None:
            out_path = os.path.join(save_dir, f"prediction_{i+1}.png")
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            paths.append(out_path)
            plt.close(fig)
        else:
            plt.show()
    return paths

def main() -> List[str]:
    """Run inference, report Dice stats, and save visualizations.

    Returns:
        List of file paths for the saved visualization images (3–5 items).
    """
    # Data: only need the test loader
    _, _, test_loader = get_dataloaders(batch_size=8)

    # Model
    model = UNet(in_channels=1, out_channels=1).to(DEVICE)

    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"Checkpoint not found at {CKPT_PATH}")
    state = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    # Tracking per-sample dice across the entire test set
    per_sample_dices: List[float] = []

    # Collect samples for visualization
    collected_images: List[torch.Tensor] = []
    collected_masks: List[torch.Tensor] = []
    collected_preds: List[torch.Tensor] = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            preds = model(images)

            # collect per-sample dice
            dices_batch = dice_per_sample(preds, masks, threshold=THRESHOLD).detach().cpu().tolist()
            per_sample_dices.extend([float(d) for d in dices_batch])

            # collect up to NUM_SAMPLES_TO_SHOW samples for visualization
            remaining = max(0, NUM_SAMPLES_TO_SHOW - len(collected_images))
            if remaining > 0:
                take = min(remaining, images.size(0))
                collected_images.extend([images[j].detach().cpu() for j in range(take)])
                collected_masks.extend([masks[j].detach().cpu() for j in range(take)])
                collected_preds.extend([preds[j].detach().cpu() for j in range(take)])

    # Aggregate statistics
    mean_dice = sum(per_sample_dices) / len(per_sample_dices)
    over_09 = sum(1 for d in per_sample_dices if d >= 0.9)
    under_09 = sum(1 for d in per_sample_dices if d < 0.9)

    print(f"Mean Dice on Test Set: {mean_dice:.4f}")
    print(f"Samples with Dice >= 0.90: {over_09}")
    print(f"Samples with Dice <  0.90: {under_09}")

    # Visualize 3–5 examples side-by-side and save figures
    save_dir = os.path.join(os.path.dirname(CKPT_PATH), "predictions")
    n = max(3, min(NUM_SAMPLES_TO_SHOW, 5))
    images_tensor = torch.stack(collected_images[:n], dim=0)
    masks_tensor = torch.stack(collected_masks[:n], dim=0)
    preds_tensor = torch.stack(collected_preds[:n], dim=0)
    saved_paths = visualize_samples(images_tensor, masks_tensor, preds_tensor, num=n, save_dir=save_dir)

    # Return file paths for convenience (e.g., notebook display)
    return saved_paths


if __name__ == "__main__":
    paths = main()
    if len(paths) > 0:
        print("Saved side-by-side predictions:")
        for p in paths:
            print(f" - {p}")
