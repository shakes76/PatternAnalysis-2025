import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """
    Double convolutional: Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    """
    def __init__(self, input_channel: int, output_channel: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channel, output_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor):
        return self.block(x)


class DownSample(nn.Module):
    """
    Down sampling: MaxPooling halves space + double convolution
    """
    def __init__(self, input_channel: int, output_channel: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(input_channel, output_channel)
    
    def forward(self, x: torch.Tensor):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpSample(nn.Module):
    """
    Up sampling: Transpose, space x 2 + concat skip + double convolution
    """
    def __init__(self, input_channel: int, output_channel: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(input_channel, input_channel // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(input_channel, output_channel)
    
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
    UNet baseline
    """
    def __init__(self, input_channel: int = 1, num_class: int = 4, base_channel: int = 32):
        super().__init__()
        # Double channel for every downsampling
        c1, c2, c3, c4, c5 = base_channel, base_channel * 2, base_channel * 4, base_channel * 8, base_channel * 16
        
        self.input_cov = DoubleConv(input_channel, c1)
        self.down1 = DownSample(c1, c2)
        self.down2 = DownSample(c2, c3)
        self.down3 = DownSample(c3, c4)
        self.down4 = DownSample(c4, c5)
        
        self.up1 = UpSample(c5, c4)
        self.up2 = UpSample(c4, c3)
        self.up3 = UpSample(c3, c2)
        self.up4 = UpSample(c2, c1)
        self.output_conv = OutConv(c1, num_class)
    
    def forward(self, x:torch.Tensor):
        x1 = self.input_cov(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)


        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.output_conv(x)
        return logits 


if __name__ == "__main__":
    u_net = UNet(input_channel=1, num_class=1, base_channel=16)
    x = torch.rand(2, 1, 256, 256)
    y = u_net(x)
    print("Input: ", x.shape, "Output: ", y.shape)
