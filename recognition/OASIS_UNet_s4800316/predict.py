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
    """Batch-average Dice coefficient on binarized predictions for monitoring."""
    pred_bin = (pred >= threshold).float()
    target = target.float()
    smooth = 1.0
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean().item()

@torch.no_grad()
def dice_per_sample(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Per-sample Dice scores as a 1D tensor of length batch_size."""
    pred_bin = (pred >= threshold).float()
    target = target.float()
    smooth = 1.0
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice

def visualize_samples(images, masks, preds, num: int = 3, save_dir: str | None = None) -> List[str]:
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
