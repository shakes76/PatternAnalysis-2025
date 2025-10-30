import torch
import torch.nn as nn
import torch.nn.functional as F


def get_norm2d(norm: str, num_ch: int, gn_groups: int = 8):
    """
    Return a 2D normalization layer by name.
    """
    norm = (norm or "batch").lower()
    if norm == "batch":
        return nn.BatchNorm2d(num_ch)
    if norm == "instance":
        return nn.InstanceNorm2d(num_ch, affine=True, track_running_stats=False)
    raise ValueError(f"Unknown norm: {norm}")


class ResidualBlock(nn.Module):
    """
    Residual block:
      Conv3x3 -> Norm -> ReLU -> (Dropout) -> Conv3x3 -> Norm -> +skip -> ReLU
    """
    def __init__(self, in_ch: int, out_ch: int,
                 norm: str = "batch", dropout: float = 0.0, gn_groups: int = 8):
        super().__init__()
        self.proj = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            get_norm2d(norm, out_ch, gn_groups),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if (dropout and dropout > 0) else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            get_norm2d(norm, out_ch, gn_groups),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        y = self.block(x)
        y = y + self.proj(x)
        return self.act(y)


class DownSample(nn.Module):
    """
    Downsampling: MaxPool(2) -> ResidualBlock
    """
    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", dropout: float = 0.0, gn_groups: int = 8):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ResidualBlock(in_ch, out_ch, norm=norm, dropout=dropout, gn_groups=gn_groups)
    
    def forward(self, x: torch.Tensor):
        return self.conv(self.pool(x))


class UpSample(nn.Module):
    """
    Upsampling: ConvTranspose2d(2x) -> concat skip -> ResidualBlock
    """
    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", dropout: float = 0.0, gn_groups: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ResidualBlock(in_ch, out_ch, norm=norm, dropout=dropout, gn_groups=gn_groups)
        
    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        x = self.up(x)
        # pad if needed (due to rounding)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        if dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)
    

class OutConv(nn.Module):
    """
    1x1 conv to logits (C channels)
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        
    def forward(self, x: torch.Tensor):
        return self.conv(x)


# UNet (improved baseline)
class UNet(nn.Module):
    """
    UNet with residual blocks, optional deep supervision.
    """
    def __init__(self, input_channel: int = 1, num_class: int = 4, base_channel: int = 32,
                 norm: str = "batch", dropout: float = 0.0,
                 attn: str = "none", deep_supervision: bool = False, gn_groups: int = 8):
        super().__init__()
        c1, c2, c3, c4, c5 = base_channel, base_channel*2, base_channel*4, base_channel*8, base_channel*16
        
        self.attn = (attn or "none").lower()
        self.deep_supervision = bool(deep_supervision)
        
        # Encoder
        self.input_conv = ResidualBlock(input_channel, c1, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down1 = DownSample(c1, c2, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down2 = DownSample(c2, c3, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down3 = DownSample(c3, c4, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down4 = DownSample(c4, c5, norm=norm, dropout=dropout, gn_groups=gn_groups)

        # Decoder
        self.up1 = UpSample(c5, c4, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up2 = UpSample(c4, c3, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up3 = UpSample(c3, c2, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up4 = UpSample(c2, c1, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.output_conv = OutConv(c1, num_class)

        # Deep supervision (aux logits from decoder)
        if self.deep_supervision:
            self.aux1 = OutConv(base_channel*8, num_class)
            self.aux2 = OutConv(base_channel*4, num_class)
            self.aux3 = OutConv(base_channel*2, num_class)


    def forward(self, x: torch.Tensor):
        # Encoder
        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder (+ taps for deep supervision)
        x  = self.up1(x5, x4); out1 = x
        x  = self.up2(x,  x3); out2 = x
        x  = self.up3(x,  x2); out3 = x
        x  = self.up4(x,  x1)
        main = self.output_conv(x)

        if not self.deep_supervision:
            return main
        
        def up_to_main(t):
            return F.interpolate(t, size=main.shape[-2:], mode="bilinear", align_corners=False)
        aux1 = up_to_main(self.aux1(out1))
        aux2 = up_to_main(self.aux2(out2))
        aux3 = up_to_main(self.aux3(out3))
        return [main, aux1, aux2, aux3]
