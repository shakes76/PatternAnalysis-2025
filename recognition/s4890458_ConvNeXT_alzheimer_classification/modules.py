"""
ConvNeXt model for Alzheimer's Disease classification

Uses ConvNeXt architecture with ImageNet pretrained weights for binary classification
of brain images (Normal vs Alzheimer's Disease).
"""

import torch
import torch.nn as nn
import timm


class ConvNeXtADClassifier(nn.Module):
    def __init__(self, model_name='convnext_base', num_classes=2, pretrained=True, dropout=0.5):
        super(ConvNeXtADClassifier, self).__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            features_only=False,
            global_pool='',
            drop_path_rate=0.2
        )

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
        features = self.backbone(x)

        if isinstance(features, (list, tuple)):
            features = features[-1]

        if len(features.shape) == 4:
            features = self.global_pool(features).flatten(1)

        logits = self.classifier(features)

        return logits

    def get_features(self, x):
        with torch.no_grad():
            features = self.backbone(x)
            if isinstance(features, (list, tuple)):
                features = features[-1]
            if len(features.shape) == 4:
                features = self.global_pool(features).flatten(1)
        return features


def create_model(model_name='convnext_base', num_classes=2, pretrained=True, dropout=0.5):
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
