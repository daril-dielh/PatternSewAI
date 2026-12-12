"""Modèle PyTorch bi-vue (face + dos) pour la prédiction de style et paramètres."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class DualViewPantsNet(nn.Module):
    """Encodeur partagé pour vue de face et vue de dos avec double tête de sortie."""

    # num_params=5 : union des vecteurs de paramètres des deux datasets
    # (pants_straight_sides : length, crotch_depth, low_wideness ;
    #  wb_pants_straight : + wideness, wb_thickness).
    def __init__(self, num_styles: int = 2, num_params: int = 5, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        # Remplacement de la tête de classification ImageNet pour extraire le vecteur de caractéristiques.
        backbone.fc = nn.Identity()

        # Encodeur siamois partagé : les vues face et dos passent dans le même ResNet18.
        self.encoder = backbone
        self.fusion = nn.Sequential(
            nn.Linear(feat_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.style_head = nn.Linear(256, num_styles)
        self.param_head = nn.Linear(256, num_params)

    def forward(self, front: torch.Tensor, back: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne les logits de style et les paramètres géométriques prédits."""
        front_feat = self.encoder(front)
        back_feat = self.encoder(back)
        fused = self.fusion(torch.cat([front_feat, back_feat], dim=1))
        return self.style_head(fused), self.param_head(fused)
