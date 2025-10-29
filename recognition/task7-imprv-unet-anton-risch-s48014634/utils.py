import torch


def calc_dice_score(pred, target, num_classes, epsilon=1e-8):
    """
    calc average dice score across all classes

    Args:
        pred: predicted labels (batch_size, h, w, d) - already argmax'd
        target: ground truth labels (batch_size, h, w, d)
        num_classes: number of classes
        epsilon: small value to avoid division by zero

    Returns:
        average dice score across all classes
    """
    dice_scores = []

    for class_idx in range(num_classes):
        pred_class = (pred == class_idx).float()
        target_class = (target == class_idx).float()

        intersection = torch.sum(pred_class * target_class)
        union = torch.sum(pred_class) + torch.sum(target_class)

        dice = (2.0 * intersection + epsilon) / (union + epsilon)
        dice_scores.append(dice)

    return torch.mean(torch.stack(dice_scores))