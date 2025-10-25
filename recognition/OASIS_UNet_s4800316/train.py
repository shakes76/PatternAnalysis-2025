import os
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from modules import UNet
from dataset import get_dataloaders


# --- Configs (hardcoded) ---
BATCH_SIZE = 8
EPOCHS = 80
LR = 1e-4
IMG_SIZE = (128, 128)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PATH = "./outputs/best_model.pth"


def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    smooth = 1.0
    pred = pred.contiguous()
    target = target.contiguous()
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    loss = 1 - (
        (2.0 * intersection + smooth)
        / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)
    )
    return loss.mean()

@torch.no_grad()
def dice_coeff(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute Dice coefficient on binarized predictions for monitoring."""
    pred_bin = (pred >= threshold).float()
    target = target.float()
    smooth = 1.0
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return dice.mean().item()