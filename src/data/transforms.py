"""Prétraitements d'images pour les vues face et dos des pantalons."""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Construit la transformation d'entraînement avec augmentations photométriques et géométriques."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            # Simule les variations d'éclairage et de cadrage rencontrées sur photos réelles.
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04),
            transforms.RandomAffine(degrees=6, translate=(0.04, 0.04), scale=(0.94, 1.06)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Construit la transformation standard pour validation et inférence."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            # Moyenne et écart-type ImageNet requis par le backbone ResNet18.
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
