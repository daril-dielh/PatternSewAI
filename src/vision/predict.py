"""Inférence sur une paire d'images (face, dos) avec DualViewPantsNet."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.transforms import build_eval_transforms
from src.geometry.parametric import classify_garment_length
from src.vision.evaluate import DEFAULT_CHECKPOINT, load_model
from src.vision.train import PARAM_NAMES, STYLE_NAMES, resolve_param_range


def _fallback_prediction(
    front_path: Path,
    back_path: Path,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Retourne une prédiction de repli explicite si aucun checkpoint n'est disponible."""
    return {
        "style": "pants_straight_sides",
        "cut_category": "pantalon",
        "confidence": 0.0,
        "parameters": {
            "length": 0.9,
            "crotch_depth": 0.5,
            "low_wideness": 0.0,
        },
        "mode": "fallback",
        "source": {
            "front": str(front_path),
            "back": str(back_path),
            "checkpoint": str(checkpoint_path),
        },
    }


def predict_from_images(
    front_path: Path,
    back_path: Path,
    checkpoint_path: Path | None = None,
    allow_fallback: bool = False,
) -> dict[str, Any]:
    """Prédit le style et les paramètres géométriques d'un pantalon à partir de 2 vues.

    Paramètres
    ----------
    front_path, back_path : Path
        Chemins vers les photographies face et dos du pantalon.
    checkpoint_path : Path | None
        Checkpoint PyTorch entraîné (défaut : `checkpoints/dual_view_pants.pt`).
    allow_fallback : bool
        Si True et que le checkpoint est absent, retourne des valeurs de repli
        signalées par `mode="fallback"` (utile pour tester l'UI avant entraînement).
    """
    ckpt = checkpoint_path or DEFAULT_CHECKPOINT
    if not ckpt.is_file():
        if allow_fallback:
            for path in (front_path, back_path):
                with Image.open(path) as img:
                    img.load()
            return _fallback_prediction(front_path, back_path, ckpt)
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt}. "
            "Entraînez d'abord le modèle avec : uv run python -m src.vision.train"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(ckpt, device)
    transform = build_eval_transforms(image_size=224)

    with Image.open(front_path) as img:
        front_tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
    with Image.open(back_path) as img:
        back_tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        style_logits, param_pred = model(front_tensor, back_tensor)
        probs = torch.softmax(style_logits, dim=1)[0].cpu()

    style_names: list[str] = checkpoint.get("style_names", STYLE_NAMES)
    param_names: list[str] = checkpoint.get("param_names", PARAM_NAMES)
    ranges: dict[str, Any] = checkpoint.get("param_ranges", {})

    style_idx = int(probs.argmax().item())
    style = style_names[style_idx]
    confidence = float(probs[style_idx].item())

    # Dé-normalisation par style à partir des intervalles enregistrés dans le checkpoint.
    parameters: dict[str, float] = {}
    for j, name in enumerate(param_names):
        if style == "pants_straight_sides" and name in {"wideness", "wb_thickness"}:
            # Les pantalons sans ceinture ne possèdent pas ces deux paramètres.
            continue
        low, high = resolve_param_range(ranges, style, name)
        span = high - low if high != low else 1.0
        parameters[name] = float(param_pred[0, j].cpu().item() * span + low)

    return {
        "style": style,
        "cut_category": classify_garment_length(parameters),
        "confidence": confidence,
        "parameters": parameters,
        "mode": "model",
        "source": {
            "front": str(front_path),
            "back": str(back_path),
            "checkpoint": str(ckpt),
        },
    }


def main() -> None:
    """Point d'entrée CLI pour tester une prédiction sur 2 images."""
    parser = argparse.ArgumentParser(description="Inférence bi-vue PatternSewAI.")
    parser.add_argument("--front", type=Path, required=True, help="Chemin vue de face.")
    parser.add_argument("--back", type=Path, required=True, help="Chemin vue de dos.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    result = predict_from_images(args.front, args.back, args.checkpoint)
    print(f"Style prédit : {result['style']} (confiance={result['confidence']:.2%})")
    for name, val in result["parameters"].items():
        print(f"  {name:>16} : {val:.4f}")


if __name__ == "__main__":
    main()
