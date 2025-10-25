import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm2d -> ReLU blocks."""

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