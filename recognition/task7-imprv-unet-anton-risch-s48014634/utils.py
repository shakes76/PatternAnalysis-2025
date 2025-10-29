import torch
from typing import List


def calculate_dice_score(pred_mask: torch.Tensor, true_mask: torch.Tensor, num_classes: int) -> List[float]:
    """
    calculate dice score coefficient for each class

    Args:
        pred_mask: predicted mask (batch_size, height, width, depth)
        true_mask: true mask (batch_size, height, width, depth)
        num_classes: number of classes

    Returns:
        dice_scores: list of dice scores for each class
    """
    dice_scores = []
    pred_classes = torch.argmax(pred_mask, dim=1)
    for class_idx in range(num_classes):
        pred_binary = (pred_classes == class_idx).float()
        true_binary = (true_mask == class_idx).float()
        intersection = torch.sum(pred_binary * true_binary)
        union = torch.sum(pred_binary) + torch.sum(true_binary)
        if union > 0:
            dice = (2.0 * intersection) / (union + 1e-8)
        else:
            dice = 1.0

        dice_scores.append(dice.item())

    return dice_scores
