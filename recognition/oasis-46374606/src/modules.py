import torch
import torch.nn as nn
import torch.nn.functional as F

# Norm
def get_norm2d(norm: str, num_ch: int, gn_groups: int = 8):
    norm = (norm or "batch").lower()
    if norm == "batch":
        return nn.BatchNorm2d(num_ch)
    if norm == "instance":
        return nn.InstanceNorm2d(num_ch, affine=True, track_running_stats=False)
    raise ValueError(f"Unknown norm: {norm}")


class ResidualBlock(nn.Module):
    """
    ResidualBlock: Conv -> IN -> ReLU -> Dropout -> Conv -> IN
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

# class DoubleConv(nn.Module):
#     """
#     Double convolutional: Conv -> BN -> ReLU -> Conv -> BN -> ReLU
#     """
#     def __init__(self, input_channel: int, output_channel: int):
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Conv2d(input_channel, output_channel, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(output_channel),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(output_channel, output_channel, kernel_size=3, padding=1, bias=False),
#             nn.BatchNorm2d(output_channel),
#             nn.ReLU(inplace=True),
#         )
    
#     def forward(self, x: torch.Tensor):
#         return self.block(x)


class DownSample(nn.Module):
    """
    Down sampling: MaxPooling halves space + double convolution
    """
    def __init__(self, in_ch: int, out_ch: int, norm: str = "batch", dropout: float = 0.0, gn_groups: int = 8):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        # self.conv = DoubleConv(input_channel, output_channel)
        self.conv = ResidualBlock(in_ch, out_ch, norm=norm, dropout=dropout, gn_groups=gn_groups)
    
    def forward(self, x: torch.Tensor):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpSample(nn.Module):
    """
    Up sampling: Transpose, space x 2 + concat skip + double convolution
    """
    def __init__(self, input_channel: int, output_channel: int, norm: str = "batch", dropout: float = 0.0, gn_groups: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose2d(input_channel, input_channel // 2, kernel_size=2, stride=2)
        # self.conv = DoubleConv(input_channel, output_channel)
        self.conv = ResidualBlock(input_channel, output_channel, norm=norm, dropout=dropout, gn_groups=gn_groups)
        
    def forward(self, x: torch.Tensor, skip: torch.Tensor):
        x = self.up(x)
        
        # Dimensional error alignment
        diff_Y = skip.size(2) - x.size(2)
        diff_X = skip.size(3) - x.size(3)
        
        if diff_Y != 0 or diff_X != 0:
            x = nn.functional.pad(x, [diff_X // 2, diff_X - diff_X // 2, diff_Y // 2, diff_Y - diff_Y // 2])
        
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x
    

class OutConv(nn.Module):
    """
    Out convolution 1 x 1, map the number of channels to logits
    """
    def __init__(self, input_channel: int, output_channel: int):
        super().__init__()
        self.conv = nn.Conv2d(input_channel, output_channel, kernel_size=1)
        
    def forward(self, x: torch.Tensor):
        return self.conv(x)
    

class UNet(nn.Module):
    """
    UNet baseline - UNet Improved
    """
    def __init__(self, input_channel: int = 1, num_class: int = 4, base_channel: int = 32,
                 norm: str = "batch", dropout: float = 0.0,
                 attn: str = "none", deep_supervision: bool = False, gn_groups: int = 8):
        super().__init__()
        
        # Double channel for every downsampling
        c1, c2, c3, c4, c5 = base_channel, base_channel * 2, base_channel * 4, base_channel * 8, base_channel * 16
        
        self.attn = (attn or "none").lower()
        self.deep_supervision = bool(deep_supervision)
        
        # self.input_conv = DoubleConv(input_channel, c1)
        # self.down1 = DownSample(c1, c2)
        # self.down2 = DownSample(c2, c3)
        # self.down3 = DownSample(c3, c4)
        # self.down4 = DownSample(c4, c5)
        
        # self.up1 = UpSample(c5, c4)
        # self.up2 = UpSample(c4, c3)
        # self.up3 = UpSample(c3, c2)
        # self.up4 = UpSample(c2, c1)
        # self.output_conv = OutConv(c1, num_class)
        
        self.input_conv = ResidualBlock(input_channel, c1, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down1 = DownSample(c1, c2, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down2 = DownSample(c2, c3, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down3 = DownSample(c3, c4, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.down4 = DownSample(c4, c5, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up1 = UpSample(c5, c4, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up2 = UpSample(c4, c3, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up3 = UpSample(c3, c2, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.up4 = UpSample(c2, c1, norm=norm, dropout=dropout, gn_groups=gn_groups)
        self.output_conv = OutConv(c1, num_class)

        if self.deep_supervision:
            self.aux1 = OutConv(base_channel*8, num_class)
            self.aux2 = OutConv(base_channel*4, num_class)
            self.aux3 = OutConv(base_channel*2, num_class)
            
    def forward(self, x:torch.Tensor):
        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # x = self.up1(x5, x4)
        # x = self.up2(x, x3)
        # x = self.up3(x, x2)
        # x = self.up4(x, x1)
        # logits = self.output_conv(x)
        # return logits 
        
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

if __name__ == "__main__":
    # u_net = UNet(input_channel=1, num_class=4, base_channel=16)
    
    u_net = UNet(input_channel=1, num_class=4, base_channel=16, norm="instance", dropout=0.1, deep_supervision=True)
    
    # x = torch.randn(2, 1, 256, 256)
    
    x = torch.randn(1, 1, 256, 256)
    y = u_net(x)
    
    # print("Input: ", x.shape, "Output: ", y.shape)
    print(type(y), [t.shape for t in y])