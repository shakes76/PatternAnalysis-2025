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