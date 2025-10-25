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

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion_bce: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Tuple[float, float]:
    model.train()
    running_loss: float = 0.0
    running_dice: float = 0.0
    steps = 0
    total = len(loader)

    for i, (images, masks) in enumerate(loader, 1):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        preds = model(images)
        bce = criterion_bce(preds, masks)
        loss = 0.5 * bce + 0.5 * dice_loss(preds, masks)
        loss.backward()
        optimizer.step()

        batch_loss = loss.item()
        batch_dice = dice_coeff(preds.detach(), masks.detach())
        running_loss += batch_loss
        running_dice += batch_dice
        steps += 1

        print(f"Train batch {i}/{total}: loss {batch_loss:.4f}, dice {batch_dice:.4f}")

    return running_loss / max(steps, 1), running_dice / max(steps, 1)

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion_bce: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    running_loss: float = 0.0
    running_dice: float = 0.0
    steps = 0
    total = len(loader)

    for i, (images, masks) in enumerate(loader, 1):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        preds = model(images)
        bce = criterion_bce(preds, masks)
        loss = 0.5 * bce + 0.5 * dice_loss(preds, masks)

        batch_loss = loss.item()
        batch_dice = dice_coeff(preds, masks)
        running_loss += batch_loss
        running_dice += batch_dice
        steps += 1

        print(f"Val   batch {i}/{total}: loss {batch_loss:.4f}, dice {batch_dice:.4f}")

    return running_loss / max(steps, 1), running_dice / max(steps, 1)

def plot_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_dices: List[float],
    val_dices: List[float],
    save_dir: str,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 4))
    # Loss subplot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("BCE+Dice Loss")
    plt.legend()

    # Dice subplot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_dices, label="Train Dice")
    plt.plot(epochs, val_dices, label="Val Dice")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.title("Dice Coefficient")
    plt.legend()
    plt.tight_layout()

    fig_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(fig_path)
    plt.close()
