"""
Improved UNet Architecture for Medical Image Segmentation
=========================================================

This module implements the 2D Improved UNet architecture for HipMRI prostate segmentation.
Based on: "Isensee, F., et al. (2019). nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation."

The Improved UNet includes:
- Instance normalisation instead of batch normalisation
- Leaky ReLU activations
- Deep supervision
- Residual connections
- Proper upsampling with transposed convolutions

This implementation is adapted for 4-class prostate segmentation (background + 3 prostate regions).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class InstanceNorm2d(nn.Module):
    """Instance Normalisation layer"""
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
    
    def forward(self, x):
        # Calculate mean and variance over spatial dimensions
        mean = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        
        # Normalise
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # Apply learnable parameters
        return self.weight.view(1, -1, 1, 1) * x_norm + self.bias.view(1, -1, 1, 1)


class ConvBlock(nn.Module):
    """
    Convolutional block with instance normalisation and LeakyReLU
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, 
                 stride: int = 1, padding: int = 1, use_norm: bool = True):
        super().__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_norm)
        
        if use_norm:
            self.norm = InstanceNorm2d(out_channels)
        else:
            self.norm = None
        
        self.activation = nn.LeakyReLU(0.01, inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        x = self.activation(x)
        return x


class ResidualBlock(nn.Module):
    """
    Residual block for the encoder path
    """
    def __init__(self, channels: int):
        super().__init__()
        
        self.conv1 = ConvBlock(channels, channels)
        self.conv2 = ConvBlock(channels, channels)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        return out + residual


class EncoderBlock(nn.Module):
    """
    Encoder block with downsampling
    """
    def __init__(self, in_channels: int, out_channels: int, use_residual: bool = True):
        super().__init__()
        
        self.conv1 = ConvBlock(in_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)
        
        if use_residual:
            self.residual = ResidualBlock(out_channels)
        else:
            self.residual = None
        
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        
        if self.residual is not None:
            x = self.residual(x)
        
        # Store for skip connection
        skip = x
        
        # Downsample
        x = self.pool(x)
        
        return x, skip


class DecoderBlock(nn.Module):
    """
    Decoder block with upsampling and skip connections
    """
    def __init__(self, in_channels: int, out_channels: int, skip_channels: int):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, 2)
        
        self.conv1 = ConvBlock(in_channels // 2 + skip_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)
    
    def forward(self, x, skip):
        # Upsample
        x = self.upsample(x)
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Apply convolutions
        x = self.conv1(x)
        x = self.conv2(x)
        
        return x


class ImprovedUNet(nn.Module):
    """
    2D Improved UNet architecture for prostate segmentation
    
    Architecture:
    - Encoder path with residual blocks and instance normalisation
    - Decoder path with skip connections
    - Deep supervision at multiple levels
    - Proper upsampling with transposed convolutions
    - Output: 4 classes (background + 3 prostate regions)
    """
    
    def __init__(self, in_channels: int = 1, num_classes: int = 4, 
                 base_channels: int = 32, deep_supervision: bool = True):
        super().__init__()
        
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        
        # Encoder path
        self.encoder1 = EncoderBlock(in_channels, base_channels, use_residual=False)
        self.encoder2 = EncoderBlock(base_channels, base_channels * 2)
        self.encoder3 = EncoderBlock(base_channels * 2, base_channels * 4)
        self.encoder4 = EncoderBlock(base_channels * 4, base_channels * 8)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBlock(base_channels * 8, base_channels * 16),
            ConvBlock(base_channels * 16, base_channels * 16),
            ResidualBlock(base_channels * 16)
        )
        
        # Decoder path
        self.decoder4 = DecoderBlock(base_channels * 16, base_channels * 8, base_channels * 8)
        self.decoder3 = DecoderBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.decoder2 = DecoderBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.decoder1 = DecoderBlock(base_channels * 2, base_channels, base_channels)
        
        # Final classification layers
        self.final_conv = nn.Conv2d(base_channels, num_classes, 1)
        
        # Deep supervision outputs
        if deep_supervision:
            self.deep_sup4 = nn.Conv2d(base_channels * 8, num_classes, 1)
            self.deep_sup3 = nn.Conv2d(base_channels * 4, num_classes, 1)
            self.deep_sup2 = nn.Conv2d(base_channels * 2, num_classes, 1)
    
    def forward(self, x):
        # Encoder path
        x1, skip1 = self.encoder1(x)
        x2, skip2 = self.encoder2(x1)
        x3, skip3 = self.encoder3(x2)
        x4, skip4 = self.encoder4(x3)
        
        # Bottleneck
        x5 = self.bottleneck(x4)
        
        # Decoder path
        x6 = self.decoder4(x5, skip4)
        x7 = self.decoder3(x6, skip3)
        x8 = self.decoder2(x7, skip2)
        x9 = self.decoder1(x8, skip1)
        
        # Final output
        output = self.final_conv(x9)
        
        if self.deep_supervision and self.training:
            # Deep supervision outputs (upsampled to original size)
            deep_sup4 = F.interpolate(self.deep_sup4(x6), size=x.shape[2:], mode='bilinear', align_corners=False)
            deep_sup3 = F.interpolate(self.deep_sup3(x7), size=x.shape[2:], mode='bilinear', align_corners=False)
            deep_sup2 = F.interpolate(self.deep_sup2(x8), size=x.shape[2:], mode='bilinear', align_corners=False)
            
            return output, [deep_sup2, deep_sup3, deep_sup4]
        
        return output


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks
    """
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Convert to probabilities
        inputs = F.softmax(inputs, dim=1)
        
        # Handle 4D targets (batch, 1, H, W) by squeezing the channel dimension
        if targets.dim() == 4 and targets.size(1) == 1:
            targets = targets.squeeze(1)
        
        # Flatten tensors
        inputs = inputs.view(inputs.size(0), inputs.size(1), -1)
        targets = targets.view(targets.size(0), -1)
        
        # Convert targets to one-hot
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).permute(0, 2, 1).float()
        
        # Calculate Dice coefficient for each class
        intersection = (inputs * targets_one_hot).sum(dim=2)
        union = inputs.sum(dim=2) + targets_one_hot.sum(dim=2)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Return mean Dice loss (1 - Dice)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Combined Dice Loss and Cross Entropy Loss
    """
    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5, 
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice_loss = self.dice_loss(inputs, targets)
        
        # Handle 4D targets for cross-entropy loss
        if targets.dim() == 4 and targets.size(1) == 1:
            targets = targets.squeeze(1)
        
        ce_loss = self.ce_loss(inputs, targets)
        
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """
    Calculate Dice coefficient for evaluation (per-class)
    
    Args:
        pred: Predicted segmentation (B, C, H, W)
        target: Ground truth segmentation (B, H, W) or (B, 1, H, W)
        smooth: Smoothing factor
        
    Returns:
        Dice coefficient for each class (tensor of size C)
    """
    # Convert to probabilities
    pred = F.softmax(pred, dim=1)
    
    # Handle 4D targets (batch, 1, H, W) by squeezing the channel dimension
    if target.dim() == 4 and target.size(1) == 1:
        target = target.squeeze(1)
    
    # Flatten tensors
    pred = pred.view(pred.size(0), pred.size(1), -1)
    target = target.view(target.size(0), -1)
    
    # Convert target to one-hot
    target_one_hot = F.one_hot(target, num_classes=pred.size(1)).permute(0, 2, 1).float()
    
    # Calculate Dice coefficient for each class
    intersection = (pred * target_one_hot).sum(dim=2)
    union = pred.sum(dim=2) + target_one_hot.sum(dim=2)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return dice.mean(dim=0)  # Average over batch, returns per-class Dice


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """
    Calculate Intersection over Union (IoU) for evaluation (per-class)
    
    Args:
        pred: Predicted segmentation (B, C, H, W)
        target: Ground truth segmentation (B, H, W) or (B, 1, H, W)
        smooth: Smoothing factor
        
    Returns:
        IoU score for each class (tensor of size C)
    """
    # Convert to probabilities
    pred = F.softmax(pred, dim=1)
    
    # Handle 4D targets (batch, 1, H, W) by squeezing the channel dimension
    if target.dim() == 4 and target.size(1) == 1:
        target = target.squeeze(1)
    
    # Flatten tensors
    pred = pred.view(pred.size(0), pred.size(1), -1)
    target = target.view(target.size(0), -1)
    
    # Convert target to one-hot
    target_one_hot = F.one_hot(target, num_classes=pred.size(1)).permute(0, 2, 1).float()
    
    # Calculate IoU for each class
    intersection = (pred * target_one_hot).sum(dim=2)
    union = pred.sum(dim=2) + target_one_hot.sum(dim=2) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.mean(dim=0)  # Average over batch, returns per-class IoU


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model for 4 classes
    model = ImprovedUNet(in_channels=1, num_classes=4, base_channels=32)
    model = model.to(device)
    
    # Test input
    x = torch.randn(2, 1, 256, 256).to(device)
    
    # Forward pass in eval mode (no deep supervision)
    model.eval()
    with torch.no_grad():
        output = model(x)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Expected: (2, 4, 256, 256)")
        
        # Test with deep supervision
        model.train()
        output, deep_sup = model(x)
        print(f"Main output shape: {output.shape}")
        print(f"Deep supervision outputs: {[ds.shape for ds in deep_sup]}")
        
        # Switch back to eval mode for loss testing
        model.eval()
        output = model(x)
    
    # Test loss functions
    target = torch.randint(0, 4, (2, 256, 256)).to(device)
    
    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()
    
    dice_loss_val = dice_loss(output, target)
    combined_loss_val = combined_loss(output, target)
    
    print(f"Dice Loss: {dice_loss_val.item():.4f}")
    print(f"Combined Loss: {combined_loss_val.item():.4f}")
    
    # Test metrics
    dice_coeff = dice_coefficient(output, target)
    iou = iou_score(output, target)
    
    print(f"Per-class Dice Coefficient: {dice_coeff}")
    print(f"Per-class IoU Score: {iou}")
    print(f"All classes Dice ≥ 0.75? {torch.all(dice_coeff >= 0.75)}")
    
    print("Model test completed successfully!")

