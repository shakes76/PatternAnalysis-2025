import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# set random seeds for reproducibility
torch.manual_seed(420)


class ResidualBlock(nn.Module):
    """
    3D residual block with two convolutional layers and residual connection
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # conv block: Conv3d -> BN -> ReLU -> Conv3d -> BN -> ReLU
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

        # projection layer if channel dimensions don't match
        if in_channels != out_channels:
            self.projection = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.projection = None

    def forward(self, x):
        # main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # residual connection
        if self.projection is not None:
            residual = self.projection(x)
        else:
            residual = x

        out = out + residual
        out = self.relu2(out)

        return out


class UNet3D(nn.Module):
    """
    3D improved UNet with residual connections and deep supervision

    NEW FEATURES:
    - Residual connections in encoder/decoder blocks for better gradient flow
    - Deep supervision with auxiliary outputs at decoder levels during training
    - Skip connections between encoder and decoder paths

    Args:
        in_channels: number of input channels
        num_classes: number of output classes
        init_features: number of features in the initial layer

    Returns:
        During training: tuple (final_output, aux4, aux3, aux2, aux1)
        During inference: single tensor final_output

    Example:
        >>> unet = UNet3D(in_channels=1, num_classes=6, init_features=16)
        >>> input = torch.randn(1, 1, 256, 256, 128)
        >>> unet.eval()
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

        # encoder (downsampling path with residual blocks)
        # enc1: 2 residual blocks (in_channels -> init_features)
        self.enc1_res1 = ResidualBlock(in_channels, init_features)
        self.enc1_res2 = ResidualBlock(init_features, init_features)

        # enc2: maxpool + 2 residual blocks (init_features -> init_features*2)
        self.enc2_pool = nn.MaxPool3d(2)
        self.enc2_res1 = ResidualBlock(init_features, init_features*2)
        self.enc2_res2 = ResidualBlock(init_features*2, init_features*2)

        # enc3: maxpool + 2 residual blocks (init_features*2 -> init_features*4)
        self.enc3_pool = nn.MaxPool3d(2)
        self.enc3_res1 = ResidualBlock(init_features*2, init_features*4)
        self.enc3_res2 = ResidualBlock(init_features*4, init_features*4)

        # enc4: maxpool + 2 residual blocks (init_features*4 -> init_features*8)
        self.enc4_pool = nn.MaxPool3d(2)
        self.enc4_res1 = ResidualBlock(init_features*4, init_features*8)
        self.enc4_res2 = ResidualBlock(init_features*8, init_features*8)

        # bottleneck: maxpool + 2 residual blocks (init_features*8 -> init_features*16)
        self.bottleneck_pool = nn.MaxPool3d(2)
        self.bottleneck_res1 = ResidualBlock(init_features*8, init_features*16)
        self.bottleneck_res2 = ResidualBlock(
            init_features*16, init_features*16)

        # decoder (upsampling path with residual blocks and skip connections)
        # dec4: upconv + 2 residual blocks (init_features*16 -> init_features*8 after concat)
        self.upconv4 = nn.ConvTranspose3d(
            init_features*16, init_features*8, 2, stride=2)
        self.dec4_res1 = ResidualBlock(
            init_features*16, init_features*8)  # after concat
        self.dec4_res2 = ResidualBlock(init_features*8, init_features*8)

        # dec3: upconv + 2 residual blocks (init_features*8 -> init_features*4 after concat)
        self.upconv3 = nn.ConvTranspose3d(
            init_features*8, init_features*4, 2, stride=2)
        self.dec3_res1 = ResidualBlock(
            init_features*8, init_features*4)  # after concat
        self.dec3_res2 = ResidualBlock(init_features*4, init_features*4)

        # dec2: upconv + 2 residual blocks (init_features*4 -> init_features*2 after concat)
        self.upconv2 = nn.ConvTranspose3d(
            init_features*4, init_features*2, 2, stride=2)
        self.dec2_res1 = ResidualBlock(
            init_features*4, init_features*2)  # after concat
        self.dec2_res2 = ResidualBlock(init_features*2, init_features*2)

        # dec1: upconv + 2 residual blocks (init_features*2 -> init_features after concat)
        self.upconv1 = nn.ConvTranspose3d(
            init_features*2, init_features, 2, stride=2)
        self.dec1_res1 = ResidualBlock(
            init_features*2, init_features)  # after concat
        self.dec1_res2 = ResidualBlock(init_features, init_features)

        # output layer for voxel-wise classification
        # 1x1 conv maps init_features features -> num_classes
        self.output = nn.Conv3d(init_features, num_classes, 1)

        # deep supervision auxiliary outputs
        self.aux_output4 = nn.Conv3d(init_features*8, num_classes, 1)
        self.aux_output3 = nn.Conv3d(init_features*4, num_classes, 1)
        self.aux_output2 = nn.Conv3d(init_features*2, num_classes, 1)
        self.aux_output1 = nn.Conv3d(init_features, num_classes, 1)

    def forward(self, x):
        # encoder path with residual blocks
        # 256x256x128xinit_features
        enc1_out = self.enc1_res2(self.enc1_res1(x))
        # 128x128x64xinit_features*2
        enc2_out = self.enc2_res2(self.enc2_res1(self.enc2_pool(enc1_out)))
        enc3_out = self.enc3_res2(self.enc3_res1(
            self.enc3_pool(enc2_out)))     # 64x64x32xinit_features*4
        enc4_out = self.enc4_res2(self.enc4_res1(
            self.enc4_pool(enc3_out)))     # 32x32x16xinit_features*8

        # bottleneck with residual blocks and checkpointing
        bottleneck_pooled = self.bottleneck_pool(enc4_out)
        bottleneck_out = checkpoint(
            lambda y: self.bottleneck_res2(self.bottleneck_res1(y)),
            bottleneck_pooled,
            use_reentrant=False
        )  # 16x16x8xinit_features*16

        # decoder path with residual blocks, skip connections, and deep supervision
        # upsample to 32x32x16xinit_features*8
        up4 = self.upconv4(bottleneck_out)
        cat4 = torch.cat([up4, enc4_out], dim=1)
        dec4_out = checkpoint(
            lambda y: self.dec4_res2(self.dec4_res1(y)),
            cat4,
            use_reentrant=False
        )
        aux4 = self.aux_output4(dec4_out)  # deep supervision output

        # upsample to 64x64x32xinit_features*4
        up3 = self.upconv3(dec4_out)
        cat3 = torch.cat([up3, enc3_out], dim=1)
        dec3_out = checkpoint(
            lambda y: self.dec3_res2(self.dec3_res1(y)),
            cat3,
            use_reentrant=False
        )
        aux3 = self.aux_output3(dec3_out)  # deep supervision output

        # upsample to 128x128x64xinit_features*2
        up2 = self.upconv2(dec3_out)
        cat2 = torch.cat([up2, enc2_out], dim=1)
        dec2_out = checkpoint(
            lambda y: self.dec2_res2(self.dec2_res1(y)),
            cat2,
            use_reentrant=False
        )
        aux2 = self.aux_output2(dec2_out)  # deep supervision output

        # upsample to 256x256x128xinit_features
        up1 = self.upconv1(dec2_out)
        cat1 = torch.cat([up1, enc1_out], dim=1)
        dec1_out = checkpoint(
            lambda y: self.dec1_res2(self.dec1_res1(y)),
            cat1,
            use_reentrant=False
        )
        aux1 = self.aux_output1(dec1_out)  # deep supervision output

        # final output for each class per voxel
        final_output = self.output(dec1_out)

        # return deep supervision outputs during training, final output during inference
        if self.training:
            return (final_output, aux4, aux3, aux2, aux1)
        else:
            return final_output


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


class DeepSupervisionDiceLoss(nn.Module):
    """
    dice loss with deep supervision support
    computes weighted sum of dice losses from multiple decoder outputs
    """

    def __init__(self, num_classes: int, weights: list = None, epsilon: float = 1e-8):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon

        # default weights: final output gets weight 1.0, auxiliary outputs get 0.25 each
        if weights is None:
            self.weights = [1.0, 0.25, 0.25, 0.25, 0.25]
        else:
            self.weights = weights

        # create base dice loss instance for reuse
        self.base_dice_loss = DiceLoss(
            num_classes=num_classes, epsilon=epsilon)

    def forward(self, predictions, targets: torch.Tensor) -> torch.Tensor:
        """
        calc deep supervision dice loss

        Args:
            predictions: model outputs - tuple/list of (final, aux4, aux3, aux2, aux1)
            targets: ground truth labels (batch_size, h, w, d)

        Returns:
            weighted dice loss tensor
        """
        # handle tuple/list of outputs (deep supervision)
        if not isinstance(predictions, (tuple, list)):
            raise ValueError(
                "DeepSupervisionDiceLoss expects tuple/list of outputs. "
                "Got single tensor - model should be in training mode."
            )

        # compute dice loss for each output
        losses = []
        for i, output in enumerate(predictions):
            if i < len(self.weights):
                weight = self.weights[i]
                
                # get spatial dimensions of output (batch_size, num_classes, h, w, d)
                output_shape = output.shape[2:]  # (h, w, d)
                target_shape = targets.shape[1:]  # (h, w, d)
                
                # downsample targets if output has smaller spatial dimensions
                if output_shape != target_shape:
                    # use nearest neighbor interpolation to preserve label values
                    targets_downsampled = F.interpolate(
                        targets.unsqueeze(1).float(),  # add channel dim for interpolation
                        size=output_shape,
                        mode='nearest'
                    ).squeeze(1).long()  # remove channel dim and convert back to long
                else:
                    targets_downsampled = targets
                
                loss = self.base_dice_loss(output, targets_downsampled)
                losses.append(weight * loss)

        # return weighted sum
        return sum(losses)
