"""Prétraitements d'images pour les vues face et dos des pantalons."""

from __future__ import annotations

from torchvision import transforms


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Construit la transformation standard pour validation et inférence."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            # Moyenne et écart-type ImageNet requis par le backbone ResNet18.
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
