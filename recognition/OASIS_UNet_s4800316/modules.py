"""UNet building blocks and model for 2D binary segmentation.

This module defines a compact UNet architecture composed of reusable blocks:
`DoubleConv`, `Down`, `Up`, and a `UNet` wrapper wired for 128x128 inputs.
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm2d -> ReLU blocks.

    Applies two 3x3 convolutions with padding, each followed by batch
    normalization and ReLU, preserving spatial dimensions.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute forward pass.

        Args:
            x: Input tensor shaped `(B, C_in, H, W)`.

        Returns:
            Tensor shaped `(B, C_out, H, W)`.
        """
        return self.net(x)

class Down(nn.Module):
    """Down block: DoubleConv then MaxPool.

    Returns a tuple (skip, pooled) where `skip` is the feature map
    used for the skip connection and `pooled` is passed deeper.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply DoubleConv then downsample.

        Returns a pair `(skip, pooled)` where `skip` is kept for the
        decoder skip-connection and `pooled` goes deeper in the encoder.
        """
        skip = self.conv(x)
        pooled = self.pool(skip)
        return skip, pooled

class Up(nn.Module):
    """Upscaling with ConvTranspose2d, concat with skip, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # in_channels: channels from the deeper layer
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # After concat: channels = (in_channels // 2) + skip_channels
        # For classic UNet, skip_channels == in_channels // 2
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample, concatenate with encoder feature map, and refine.

        If spatial dimensions do not match exactly (due to rounding), the
        skip tensor is center-cropped to match the upsampled tensor.
        """
        x = self.up(x)
        # Ensure spatial dims match (should for powers of 2 input). If not, center crop skip.
        if x.shape[-2:] != skip.shape[-2:]:
            # Center-crop skip to match x
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            skip = skip[:, :, dh // 2 : skip.shape[-2] - (dh - dh // 2), dw // 2 : skip.shape[-1] - (dw - dw // 2)]
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x

class UNet(nn.Module):
    """Standard 2D UNet for binary segmentation (input/output 128x128).

    Architecture:
      - Encoder: 4 levels of DoubleConv with MaxPool between levels
      - Bottleneck: DoubleConv with 1024 filters
      - Decoder: 4 levels of ConvTranspose2d + concat skip + DoubleConv
      - Final: 1x1 Conv2d followed by Sigmoid
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        # Encoder: 4 levels Conv -> BN -> ReLU -> MaxPool
        self.down1 = Down(in_channels, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 512)
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder
        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)

        # Final classifier
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning probabilities in [0, 1].

        Args:
            x: Input tensor `(B, in_channels, 128, 128)`.

        Returns:
            Probability map `(B, out_channels, 128, 128)` after sigmoid.
        """
        # Encoder with skip connections (conv -> pool)
        x1, p1 = self.down1(x)    # x1: 64 @128x128, p1: @64x64
        x2, p2 = self.down2(p1)   # x2: 128 @64x64, p2: @32x32
        x3, p3 = self.down3(p2)   # x3: 256 @32x32, p3: @16x16
        x4, p4 = self.down4(p3)   # x4: 512 @16x16, p4: @8x8

        # Bottleneck
        x5 = self.bottleneck(p4)  # 1024 @8x8

        # Decoder
        x = self.up1(x5, x4)  # 512, 16x16
        x = self.up2(x, x3)   # 256, 32x32
        x = self.up3(x, x2)   # 128, 64x64
        x = self.up4(x, x1)   # 64, 128x128

        logits = self.outc(x)  # 1, 128x128
        probs = torch.sigmoid(logits)
        return probs
