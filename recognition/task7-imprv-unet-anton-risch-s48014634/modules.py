import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# set random seeds for reproducibility
torch.manual_seed(420)


class UNet3D(nn.Module):
    """
    3d unet for prostate segmentation with skip connections

    Args:
        in_channels: number of input channels
        num_classes: number of output classes
        init_features: number of features in the initial layer

    Returns:
        None

    Example:
        >>> unet = UNet3D(in_channels=1, num_classes=6, init_features=64)
        >>> input = torch.randn(1, 1, 256, 256, 128)
        >>> output = unet(input)
        >>> print(output.shape)
        torch.Size([1, 6, 256, 256, 128])
    """

    def __init__(self, in_channels=1, num_classes=6, init_features=64):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        # init_features controls memory usage vs model capacity
        # higher values = more parameters but better feature learning
        self.init_features = init_features

        # encoder (downsampling path)
        self.enc1 = nn.Sequential(
            # first conv block, single input channel, init_features feature maps
            nn.Conv3d(in_channels, init_features, 3, padding=1),
            # batch normalisation for stable training
            nn.BatchNorm3d(init_features),
            nn.ReLU(inplace=True),            # relu activation
            # second conv, deeper features
            nn.Conv3d(init_features, init_features, 3, padding=1),
            nn.BatchNorm3d(init_features),
            nn.ReLU(inplace=True)
        )

        self.enc2 = nn.Sequential(
            # downsample spatial size by factor of 2
            nn.MaxPool3d(2),
            # increase channels from init_features -> init_features*2
            nn.Conv3d(init_features, init_features*2, 3, padding=1),
            nn.BatchNorm3d(init_features*2),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*2, init_features*2, 3, padding=1),
            nn.BatchNorm3d(init_features*2),
            nn.ReLU(inplace=True)
        )

        self.enc3 = nn.Sequential(
            nn.MaxPool3d(2),
            # increase channels to init_features*4
            nn.Conv3d(init_features*2, init_features*4, 3, padding=1),
            nn.BatchNorm3d(init_features*4),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*4, init_features*4, 3, padding=1),
            nn.BatchNorm3d(init_features*4),
            nn.ReLU(inplace=True)
        )

        self.enc4 = nn.Sequential(
            nn.MaxPool3d(2),
            # increase channels to init_features*8
            nn.Conv3d(init_features*4, init_features*8, 3, padding=1),
            nn.BatchNorm3d(init_features*8),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*8, init_features*8, 3, padding=1),
            nn.BatchNorm3d(init_features*8),
            nn.ReLU(inplace=True)
        )

        # bottleneck (lowest spatial resolution, richest features)
        self.bottleneck = nn.Sequential(
            nn.MaxPool3d(2),
            # deepest features, init_features*16 channels
            nn.Conv3d(init_features*8, init_features*16, 3, padding=1),
            nn.BatchNorm3d(init_features*16),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*16, init_features*16, 3, padding=1),
            nn.BatchNorm3d(init_features*16),
            nn.ReLU(inplace=True)
        )

        # decoder (upsampling path with skip connections)
        self.upconv4 = nn.ConvTranspose3d(
            init_features*16, init_features*8, 2, stride=2)  # upsample back to 32x32x64
        self.dec4 = nn.Sequential(
            # init_features*16 channels from concat (init_features*8 skip + init_features*8 upsampled)
            nn.Conv3d(init_features*16, init_features*8, 3, padding=1),
            nn.BatchNorm3d(init_features*8),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*8, init_features*8, 3, padding=1),
            nn.BatchNorm3d(init_features*8),
            nn.ReLU(inplace=True)
        )

        self.upconv3 = nn.ConvTranspose3d(
            init_features*8, init_features*4, 2, stride=2)  # upsample to 64x64x32
        self.dec3 = nn.Sequential(
            # concat with encoder output (init_features*4 + init_features*4)
            nn.Conv3d(init_features*8, init_features*4, 3, padding=1),
            nn.BatchNorm3d(init_features*4),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*4, init_features*4, 3, padding=1),
            nn.BatchNorm3d(init_features*4),
            nn.ReLU(inplace=True)
        )

        self.upconv2 = nn.ConvTranspose3d(
            init_features*4, init_features*2, 2, stride=2)  # upsample to 128x128x64
        self.dec2 = nn.Sequential(
            # concat with encoder output (init_features*2 + init_features*2)
            nn.Conv3d(init_features*4, init_features*2, 3, padding=1),
            nn.BatchNorm3d(init_features*2),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features*2, init_features*2, 3, padding=1),
            nn.BatchNorm3d(init_features*2),
            nn.ReLU(inplace=True)
        )

        self.upconv1 = nn.ConvTranspose3d(
            init_features*2, init_features, 2, stride=2)  # upsample to 256x256x128
        self.dec1 = nn.Sequential(
            # concat with encoder output (init_features + init_features)
            nn.Conv3d(init_features*2, init_features, 3, padding=1),
            nn.BatchNorm3d(init_features),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_features, init_features, 3, padding=1),
            nn.BatchNorm3d(init_features),
            nn.ReLU(inplace=True)
        )

        # output layer for voxel-wise classification
        # 1x1 conv maps init_features features -> num_classes
        self.output = nn.Conv3d(init_features, num_classes, 1)

    def forward(self, x):
        # encoder path with skip connections
        enc1_out = self.enc1(x)            # 256x256x128xinit_features
        enc2_out = self.enc2(enc1_out)     # 128x128x64xinit_features*2
        enc3_out = self.enc3(enc2_out)     # 64x64x32xinit_features*4
        enc4_out = self.enc4(enc3_out)     # 32x32x16xinit_features*8

        # bottleneck with gradient checkpointing
        bottleneck_out = checkpoint(self.bottleneck, enc4_out, use_reentrant=False) # 16x16x8xinit_features*16

        # decoder path with skip connections and gradient checkpointing
        # upsample to 32x32x16xinit_features*8
        up4 = self.upconv4(bottleneck_out)
        # concatenate with encoder features
        cat4 = torch.cat([up4, enc4_out], dim=1)
        dec4_out = checkpoint(self.dec4, cat4, use_reentrant=False) # refine features

        # upsample to 64x64x32xinit_features*4
        up3 = self.upconv3(dec4_out)
        cat3 = torch.cat([up3, enc3_out], dim=1)
        dec3_out = checkpoint(self.dec3, cat3, use_reentrant=False)

        # upsample to 128x128x64xinit_features*2
        up2 = self.upconv2(dec3_out)
        cat2 = torch.cat([up2, enc2_out], dim=1)
        dec2_out = checkpoint(self.dec2, cat2, use_reentrant=False)

        # upsample to 256x256x128xinit_features
        up1 = self.upconv1(dec2_out)
        cat1 = torch.cat([up1, enc1_out], dim=1)
        dec1_out = checkpoint(self.dec1, cat1, use_reentrant=False)

        # output logits for each class per voxel
        # final prediction (num_classes, h, w, d)
        output = self.output(dec1_out)

        return output


class DiceLoss(nn.Module):
    """
    multiclass dice loss for medical image segmentation
    """

    def __init__(self, num_classes: int, epsilon: float = 1e-8, reduction: str = 'mean'):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        calc dice loss between predictions and targets

        Args:
            predictions: model output logits (batch_size, num_classes, h, w, d)
            targets: ground truth labels (batch_size, h, w, d)

        Returns:
            dice loss tensor
        """
        # convert logits to probabilities
        probs = F.softmax(predictions, dim=1)

        # convert targets to one hot encoding
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes)
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        # calc dice coefficient for each class
        dice_scores = []
        for class_idx in range(self.num_classes):
            pred_class = probs[:, class_idx]
            target_class = targets_one_hot[:, class_idx]

            # calc intersection and union
            intersection = torch.sum(pred_class * target_class)
            union = torch.sum(pred_class) + torch.sum(target_class)

            # dice coefficient for this class
            dice = (2.0 * intersection + self.epsilon) / (union + self.epsilon)
            dice_scores.append(dice)

        # avg dice score across classes
        avg_dice = torch.mean(torch.stack(dice_scores))

        # return dice loss
        return 1.0 - avg_dice
