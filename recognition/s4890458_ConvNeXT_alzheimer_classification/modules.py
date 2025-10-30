"""
ConvNeXt model for Alzheimer's Disease classification

Uses ConvNeXt architecture with ImageNet pretrained weights for binary classification
of brain images (Normal vs Alzheimer's Disease).
"""

import torch
import torch.nn as nn
import timm


class ConvNeXtADClassifier(nn.Module):
    """Alzheimer's classifier built on a ConvNeXt backbone.

    This module wraps a ConvNeXt model from `timm` as a feature extractor and
    adds a lightweight classifier head for binary classification (NC vs AD).
    """
    def __init__(self, model_name='convnext_base', num_classes=2, pretrained=True, dropout=0.5):
        """Initialize the classifier with a ConvNeXt backbone.

        Args:
            model_name (str): ConvNeXt variant name (e.g., 'convnext_tiny', 'convnext_base').
            num_classes (int): Number of output classes. Defaults to 2.
            pretrained (bool): Whether to load ImageNet pre-trained weights.
            dropout (float): Dropout probability used in the classifier head.
        """
        super(ConvNeXtADClassifier, self).__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            features_only=False,
            global_pool='',
            drop_path_rate=0.2
        )

        # Prefer explicit feature dim if available, fallback to probing forward
        self.feature_dim = getattr(self.backbone, 'num_features', None)
        if self.feature_dim is None:
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, 224, 224)
                features = self.backbone(dummy_input)
                if isinstance(features, (list, tuple)):
                    self.feature_dim = features[-1].shape[1]
                else:
                    self.feature_dim = features.shape[1]

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """Compute logits for input images.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, 3, H, W).

        Returns:
            torch.Tensor: Logits tensor of shape (batch, num_classes).
        """
        # Accept grayscale by repeating to 3 channels
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # Use forward_features when present for stability across timm versions
        if hasattr(self.backbone, 'forward_features'):
            features = self.backbone.forward_features(x)
        else:
            features = self.backbone(x)

        if isinstance(features, (list, tuple)):
            features = features[-1]

        if len(features.shape) == 4:
            features = self.global_pool(features).flatten(1)

        logits = self.classifier(features)

        return logits

    def get_features(self, x):
        """Extract pooled features from the ConvNeXt backbone.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, 3, H, W).

        Returns:
            torch.Tensor: Feature tensor of shape (batch, feature_dim).
        """
        with torch.no_grad():
            if hasattr(self.backbone, 'forward_features'):
                features = self.backbone.forward_features(x)
            else:
                features = self.backbone(x)
            if isinstance(features, (list, tuple)):
                features = features[-1]
            if len(features.shape) == 4:
                features = self.global_pool(features).flatten(1)
        return features


def create_model(model_name='convnext_base', num_classes=2, pretrained=True, dropout=0.5):
    """Factory for creating a ConvNeXtADClassifier.

    Args:
        model_name (str): ConvNeXt variant name.
        num_classes (int): Number of classes for classification.
        pretrained (bool): If True, load ImageNet weights for the backbone.
        dropout (float): Dropout probability in the head.

    Returns:
        ConvNeXtADClassifier: Initialized model ready for training/inference.
    """
    model = ConvNeXtADClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout
    )
    return model


if __name__ == "__main__":
    # basic test of the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = create_model(model_name='convnext_base', num_classes=2, pretrained=True)
    model = model.to(device)

    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)

    print(f"Model created successfully!")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

class Classifier(nn.Module):
    """Lightweight classifier wrapper matching the expected external API.

    Uses a ConvNeXt backbone from timm (tiny variant) with an adaptive average
    pooling layer and a single linear classifier. Accepts grayscale inputs by
    repeating the channel dimension to three.
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )

        self.feature_dim = getattr(self.backbone, "num_features", None)
        if self.feature_dim is None:
            # Conservative fallback in case of unusual timm variants
            with torch.no_grad():
                dummy = torch.randn(1, 3, 224, 224)
                feats = self.backbone(dummy) if not hasattr(self.backbone, "forward_features") else self.backbone.forward_features(dummy)
                if isinstance(feats, (list, tuple)):
                    feats = feats[-1]
                if feats.ndim == 4:
                    feats = nn.AdaptiveAvgPool2d(1)(feats).flatten(1)
                self.feature_dim = feats.shape[1]

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        feats = self.backbone.forward_features(x) if hasattr(self.backbone, "forward_features") else self.backbone(x)
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        if feats.ndim == 4:
            feats = self.pool(feats).flatten(1)
        feats = self.dropout(feats)
        return self.classifier(feats)