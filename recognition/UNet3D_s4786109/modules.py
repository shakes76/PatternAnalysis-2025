import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvINLReLU3d(nn.Sequential):
    """Helper block to perform 3dConvolution + InstanceNorm3d + LeakyReLU"""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__(
            nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5),
            nn.LeakyReLU(0.01, inplace=True)
        )

class ResidualDoubleConv3d(nn.Module):
    """
    Building two sequential convolution block with residual connection. 
    Including skip connection to add input to output for model stability.
    """
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = ConvINLReLU3d(in_ch, out_ch, k=3, s=stride, p=1)
        self.conv2 = ConvINLReLU3d(out_ch, out_ch, k=3, s=1, p=1)
        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5)
            )
    
    def forward(self, x):
        y = self.conv2(self.conv1(x))
        if self.proj is not None:
            x = self.proj(x)
        return F.leaky_relu(y + x, 0.01, inplace=True)

def _match_spatial(x, ref):
    """Pad or crop input tensor to match spatial size of target tensor for skip connection"""
    Dz, Dy, Dx = ref.shape[-3:]
    z, y, x_ = x.shape[-3:]
    # pad if smaller
    padz, pady, padx = max(Dz - z, 0), max(Dy - y, 0), max(Dx - x_, 0)
    if padz or pady or padx:
        x = F.pad(x, [padx//2, padx-padx//2, pady//2, pady-pady//2, padz//2, padz-padz//2])
    # crop if larger
    return x[..., :Dz, :Dy, :Dx]

class UpBlock(nn.Module):
    """Upsampling block: ConvTranspose3d + ResidualDoubleConv3d"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ResidualDoubleConv3d(out_ch + skip_ch, out_ch)
    
    def forward(self, x, skip):
        x = self.up(x)
        x = _match_spatial(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet3D(nn.Module):
    """
    3D U-Net:
      - InstanceNorm3d + LeakyReLU
      - Residual double-conv at all levels
    """
    def __init__(self, in_channels=1, out_channels=6, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        self.drop = nn.Dropout3d(dropout) if dropout and dropout > 0 else nn.Identity()

        # encoder
        self.enc1 = ResidualDoubleConv3d(in_channels, 32)
        self.enc2 = ResidualDoubleConv3d(32, 64)
        self.enc3 = ResidualDoubleConv3d(64, 128)
        self.enc4 = ResidualDoubleConv3d(128, 256)

        # bottleneck
        self.bottleneck = ResidualDoubleConv3d(256, 512)

        # decoder
        self.up4 = UpBlock(512, 256, 256)
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 32, 32)

        # final
        self.final_conv = nn.Conv3d(32, out_channels, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b  = self.bottleneck(self.pool(e4))
        b  = self.drop(b)

        d4 = self.up4(b,  e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        return self.final_conv(d1)
