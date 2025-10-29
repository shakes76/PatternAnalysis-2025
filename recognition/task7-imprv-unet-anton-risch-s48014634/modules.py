import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional

# set random seeds for reproducibility
torch.manual_seed(420)
np.random.seed(420)

# device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"using device: {device}")

# hyperparameters for 3d prostate segmentation
input_size = (256, 256, 128)  # height x width x depth
num_classes = 6  # background, bladder, body, bone, rectum, prostate
batch_size = 2  # smaller batch size for 3d volumes
learning_rate = 1e-4
num_epochs = 100


class BrainUNet(nn.Module):
    """unet for brain segmentation with skip connections"""

    def __init__(self, num_classes=4):
        super().__init__()
        self.num_classes = num_classes

        # encoder (downsampling path)
        self.enc1 = nn.Sequential(
            # first conv block, 1 input channel (grayscale), 64 feature maps
            nn.Conv2d(1, 64, 3, padding=1),
            # batch normalisation for stable training
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),            # relu activation
            nn.Conv2d(64, 64, 3, padding=1),  # second conv, deeper features
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.enc2 = nn.Sequential(
            # downsample spatial size by factor of 2
            nn.MaxPool2d(2),
            # increase channels from 64 → 128
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),  # increase channels to 256
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1),  # increase channels to 512
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        # bottleneck (lowest spatial resolution, richest features)
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            # deepest features, 1024 channels
            nn.Conv2d(512, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        # decoder (upsampling path with skip connections)
        self.upconv4 = nn.ConvTranspose2d(
            1024, 512, 2, stride=2)  # upsample back to 32x32
        self.dec4 = nn.Sequential(
            # 1024 channels from concat (512 skip + 512 upsampled)
            nn.Conv2d(1024, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        self.upconv3 = nn.ConvTranspose2d(
            512, 256, 2, stride=2)  # upsample to 64x64
        self.dec3 = nn.Sequential(
            # concat with encoder output (256 + 256)
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upconv2 = nn.ConvTranspose2d(
            256, 128, 2, stride=2)  # upsample to 128x128
        self.dec2 = nn.Sequential(
            # concat with encoder output (128 + 128)
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upconv1 = nn.ConvTranspose2d(
            128, 64, 2, stride=2)  # upsample to 256x256
        self.dec1 = nn.Sequential(
            # concat with encoder output (64 + 64)
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # output layer for pixel-wise classification
        # 1x1 conv maps 64 features → num_classes
        self.output = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # encoder path with skip connections
        enc1_out = self.enc1(x)            # 256x256x64
        enc2_out = self.enc2(enc1_out)     # 128x128x128
        enc3_out = self.enc3(enc2_out)     # 64x64x256
        enc4_out = self.enc4(enc3_out)     # 32x32x512

        # bottleneck
        bottleneck_out = self.bottleneck(enc4_out)  # 16x16x1024

        # decoder path with skip connections
        up4 = self.upconv4(bottleneck_out)         # upsample to 32x32x512
        # concatenate with encoder features
        cat4 = torch.cat([up4, enc4_out], dim=1)
        dec4_out = self.dec4(cat4)                 # refine features

        up3 = self.upconv3(dec4_out)               # upsample to 64x64x256
        cat3 = torch.cat([up3, enc3_out], dim=1)
        dec3_out = self.dec3(cat3)

        up2 = self.upconv2(dec3_out)               # upsample to 128x128x128
        cat2 = torch.cat([up2, enc2_out], dim=1)
        dec2_out = self.dec2(cat2)

        up1 = self.upconv1(dec2_out)               # upsample to 256x256x64
        cat1 = torch.cat([up1, enc1_out], dim=1)
        dec1_out = self.dec1(cat1)

        # output logits for each class per pixel
        # final prediction (num_classes, h, w)
        output = self.output(dec1_out)

        return output