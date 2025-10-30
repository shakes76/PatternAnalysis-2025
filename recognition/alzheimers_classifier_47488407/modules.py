"""Model factory utilities for ConvNeXt-based experiments."""

import timm
import torch.nn as nn


def build_model(
    model_name: str = "convnext_tiny",
    num_classes: int = 2,
    in_chans: int = 3,
    pretrained: bool = True,
    dropout: float = 0.0,
    drop_path: float = 0.0,
):
    """Create and configure a ConvNeXt variant via timm.

    Parameters mirror ``timm.create_model`` so we can select the architecture
    and adjust classifier/dropout settings without touching the call sites.
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=in_chans,
        drop_rate=dropout,
        drop_path_rate=drop_path,
    )
    # Some timm models return an Identity classifier when ``num_classes`` is set.
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Identity):
        model.classifier = nn.Linear(model.num_features, num_classes)
    return model
