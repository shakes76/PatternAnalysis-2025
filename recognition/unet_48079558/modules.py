import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual block with two convolutions and skip connection"""

    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Skip connection with 1x1 conv if channels differ
        self.skip = nn.Sequential()
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.skip(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class AttentionGate(nn.Module):
    """Attention gate for focusing on relevant features"""

    def __init__(self, gate_channels, skip_channels, inter_channels):
        super(AttentionGate, self).__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        """
        :param gate: gating signal from decoder (lower resolution)
        :param skip: skip connection from encoder (higher resolution)
        """
        g1 = self.W_g(gate)
        x1 = self.W_x(skip)

        # Upsample gate to match skip dimensions if needed
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=True)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return skip * psi


class Down(nn.Module):
    """Downsampling block with residual connection"""

    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block with attention gate and residual connection"""

    def __init__(self, in_channels, out_channels, use_attention=True):
        super(Up, self).__init__()

        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)

        # Attention gate
        self.use_attention = use_attention
        if use_attention:
            self.attention = AttentionGate(
                gate_channels=in_channels // 2,
                skip_channels=in_channels // 2,
                inter_channels=in_channels // 4
            )

        self.conv = ResidualBlock(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        :param x1: input from previous layer (lower resolution)
        :param x2: skip connection from encoder (higher resolution)
        """
        x1 = self.up(x1)

        # Apply attention to skip connection
        if self.use_attention:
            x2 = self.attention(gate=x1, skip=x2)

        # Handle size mismatch
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ImprovedUNet(nn.Module):
    """
    Improved UNet with Attention Gates and Residual Connections
    """

    def __init__(self, in_channels=1, num_classes=4, base_channels=64):
        super(ImprovedUNet, self).__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes

        # Encoder
        self.inc = ResidualBlock(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        # Decoder with attention
        self.up1 = Up(base_channels * 16, base_channels * 8, use_attention=True)
        self.up2 = Up(base_channels * 8, base_channels * 4, use_attention=True)
        self.up3 = Up(base_channels * 4, base_channels * 2, use_attention=True)
        self.up4 = Up(base_channels * 2, base_channels, use_attention=True)

        # Final output
        self.outc = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder
        d4 = self.up1(x5, x4)
        d3 = self.up2(d4, x3)
        d2 = self.up3(d3, x2)
        d1 = self.up4(d2, x1)

        # Final output
        logits = self.outc(d1)

        return logits


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""

    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets, num_classes):
        """
        :param predictions: (B, C, H, W) logits
        :param targets: (B, H, W) class indices
        :param num_classes: number of segmentation classes
        """
        # Convert predictions to probabilities
        predictions = F.softmax(predictions, dim=1)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        # Calculate Dice loss per class
        dice_loss = 0
        for class_idx in range(num_classes):
            pred_class = predictions[:, class_idx, :, :]
            target_class = targets_one_hot[:, class_idx, :, :]

            intersection = (pred_class * target_class).sum(dim=(1, 2))
            union = pred_class.sum(dim=(1, 2)) + target_class.sum(dim=(1, 2))

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss += (1 - dice).mean()

        return dice_loss / num_classes


class CombinedLoss(nn.Module):
    """Combined Dice and Cross-Entropy loss"""

    def __init__(self, dice_weight=0.5, ce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, predictions, targets, num_classes):
        dice = self.dice_loss(predictions, targets, num_classes)
        ce = self.ce_loss(predictions, targets.long())
        return self.dice_weight * dice + self.ce_weight * ce


def dice_coefficient(predictions, targets, num_classes, smooth=1.0):
    """
    Calculate Dice coefficient per class
    :return: list of Dice scores for each class
    """
    # Convert predictions to class indices
    predictions = torch.argmax(predictions, dim=1)

    dice_scores = []
    for class_idx in range(num_classes):
        pred_class = (predictions == class_idx).float()
        target_class = (targets == class_idx).float()

        intersection = (pred_class * target_class).sum()
        union = pred_class.sum() + target_class.sum()

        if union == 0:
            dice = 1.0 if intersection == 0 else 0.0
        else:
            dice = (2.0 * intersection + smooth) / (union + smooth)

        dice_scores.append(dice.item())

    return dice_scores
