"""Évaluation quantitative du modèle (Accuracy style, MAE/RMSE par paramètre).

Lancement (depuis la racine du projet) :
    uv run python -m src.vision.evaluate --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import PantsDataset
from src.data.transforms import build_eval_transforms
from src.vision.model import DualViewPantsNet
from src.vision.train import DEFAULT_INDEX, PARAM_NAMES, PROJECT_ROOT, collate_batch

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "dual_view_pants.pt"


def load_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[DualViewPantsNet, dict[str, Any]]:
    """Charge le modèle entraîné et ses métadonnées depuis le checkpoint."""
    # weights_only=False nécessaire pour relire les métadonnées (param_ranges, listes de noms).
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = DualViewPantsNet(
        num_styles=len(checkpoint["style_names"]),
        num_params=len(checkpoint["param_names"]),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate_predictions(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    index_path: Path = DEFAULT_INDEX,
    split: str = "test",
    batch_size: int = 16,
    limit: int | None = None,
    root_dir: Path = PROJECT_ROOT,
) -> dict[str, float]:
    """Calcule l'accuracy du style et MAE/RMSE de chaque paramètre sur le split demandé.

    Les erreurs sont exprimées dans l'unité d'origine du paramètre (dé-normalisation
    à partir de l'intervalle `range` de la spécification).
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Index introuvable : {index_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(checkpoint_path, device)

    dataset = PantsDataset(index_path, root_dir, split=split, transform=build_eval_transforms(224))
    if limit is not None:
        dataset.samples = dataset.samples[:limit]
    if len(dataset) == 0:
        raise ValueError(f"Aucun exemple trouvé pour le split '{split}' dans {index_path}.")
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_batch)

    ranges: dict[str, list[float]] = checkpoint["param_ranges"]
    param_names: list[str] = checkpoint.get("param_names", PARAM_NAMES)

    correct, total = 0, 0
    abs_err_sum = {name: 0.0 for name in param_names}
    sq_err_sum = {name: 0.0 for name in param_names}
    count = {name: 0 for name in param_names}

    with torch.no_grad():
        for batch in loader:
            style_logits, param_pred = model(batch["front"].to(device), batch["back"].to(device))
            pred_style = style_logits.argmax(dim=1).cpu()
            correct += (pred_style == batch["style"]).sum().item()
            total += len(batch["style"])

            for j, name in enumerate(param_names):
                # On ignore les paramètres absents du style (mask == 0, ex. sans ceinture).
                present = batch["mask"][:, j] > 0
                if not present.any():
                    continue
                low, high = ranges.get(name, [0.0, 1.0])
                span = high - low if high != low else 1.0
                pred_units = param_pred[:, j].cpu()[present] * span + low
                true_units = batch["targets"][:, j][present] * span + low
                err = pred_units - true_units
                abs_err_sum[name] += err.abs().sum().item()
                sq_err_sum[name] += (err**2).sum().item()
                count[name] += int(present.sum().item())

    metrics: dict[str, float] = {
        "style_accuracy": correct / max(total, 1),
        "n_samples": float(total),
    }
    for name in param_names:
        if count[name] == 0:
            continue
        metrics[f"{name}_mae"] = abs_err_sum[name] / count[name]
        metrics[f"{name}_rmse"] = (sq_err_sum[name] / count[name]) ** 0.5

    return metrics


def main() -> None:
    """Affiche les métriques sur le split choisi."""
    parser = argparse.ArgumentParser(description="Évalue le modèle bi-vue PatternSewAI.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    metrics = evaluate_predictions(args.checkpoint, args.index, args.split, limit=args.limit)
    for key, value in metrics.items():
        print(f"{key:>24} : {value:.4f}")


if __name__ == "__main__":
    main()
