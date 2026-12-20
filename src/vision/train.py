"""Script d'entraînement du modèle bi-vue.

Lancement (depuis la racine du projet, sans argument requis) :
    uv run python -m src.vision.train

Sorties :
    checkpoints/dual_view_pants.pt  (poids + métadonnées de normalisation)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import PantsDataset
from src.data.transforms import build_eval_transforms, build_train_transforms
from src.vision.model import DualViewPantsNet

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = PROJECT_ROOT / "outputs" / "dataset_index.json"
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "dual_view_pants.pt"

# Ordre fixe des paramètres = sortie de la tête `param_head` (5 valeurs).
PARAM_NAMES: list[str] = ["length", "crotch_depth", "low_wideness", "wideness", "wb_thickness"]
STYLE_NAMES: list[str] = ["pants_straight_sides", "wb_pants_straight"]


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble un lot : images, labels de style, cibles normalisées et masques de présence.

    Les paramètres absents d'un style (ex. ceinture pour pants_straight_sides) reçoivent
    une valeur 0 et un masque 0, afin de ne pas être pris en compte dans la perte.
    """
    fronts = torch.stack([item["front"] for item in batch])
    backs = torch.stack([item["back"] for item in batch])
    styles = torch.tensor([STYLE_NAMES.index(item["style"]) for item in batch])

    targets = torch.zeros(len(batch), len(PARAM_NAMES))
    mask = torch.zeros(len(batch), len(PARAM_NAMES))
    for i, item in enumerate(batch):
        for j, name in enumerate(PARAM_NAMES):
            entry = item["parameters"].get(name)
            if entry is None:
                continue
            low, high = entry["range"]
            span = high - low if high != low else 1.0
            targets[i, j] = (entry["value"] - low) / span  # normalisation min-max dans [0, 1]
            mask[i, j] = 1.0

    return {
        "front": fronts,
        "back": backs,
        "style": styles,
        "targets": targets,
        "mask": mask,
        "garment_id": [item["garment_id"] for item in batch],
    }


def param_ranges(dataset: PantsDataset) -> dict[str, dict[str, list[float]]]:
    """Récupère les intervalles de normalisation par style puis par paramètre."""
    ranges: dict[str, dict[str, list[float]]] = {}
    for item in dataset.samples:
        spec = json.loads((dataset.root_dir / item["specification"]).read_text(encoding="utf-8"))
        style_map = ranges.setdefault(item["style"], {})
        for name, entry in spec.get("parameters", {}).items():
            style_map.setdefault(name, entry["range"])
    return ranges


def resolve_param_range(
    ranges: dict[str, Any],
    style: str,
    param_name: str,
) -> list[float]:
    """Lit l'intervalle `[low, high]` (compatible format par style et ancien format plat)."""
    style_entry = ranges.get(style)
    if isinstance(style_entry, dict) and param_name in style_entry:
        return style_entry[param_name]
    flat_entry = ranges.get(param_name)
    if isinstance(flat_entry, list) and len(flat_entry) == 2:
        return flat_entry
    return [0.0, 1.0]


def build_loaders(
    index_path: Path,
    root_dir: Path,
    batch_size: int,
    limit: int | None,
) -> dict[str, DataLoader]:
    """Crée les DataLoaders train (augmenté) et évaluation (`val` sinon `test` en 80/20)."""
    train_ds = PantsDataset(
        index_path, root_dir, split="train", transform=build_train_transforms(image_size=224)
    )
    eval_transform = build_eval_transforms(image_size=224)
    eval_ds = PantsDataset(index_path, root_dir, split="val", transform=eval_transform)
    if len(eval_ds) == 0:
        # En découpage 80/20 (train/test sans split val), on suit la perte sur `test`.
        eval_ds = PantsDataset(index_path, root_dir, split="test", transform=eval_transform)

    if limit is not None:
        train_ds.samples = train_ds.samples[:limit]
        eval_ds.samples = eval_ds.samples[:limit]

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_batch,
            num_workers=0,  # 0 = sûr sous Windows/WSL
        ),
        "val": DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            num_workers=0,
        ),
    }


def compute_loss(
    style_logits: torch.Tensor,
    param_pred: torch.Tensor,
    batch: dict[str, Any],
    param_weight: float = 1.0,
) -> torch.Tensor:
    """Perte = cross-entropy (style) + MSE masquée (paramètres présents seulement)."""
    style_loss = nn.functional.cross_entropy(style_logits, batch["style"])
    sq_err = (param_pred - batch["targets"]) ** 2 * batch["mask"]
    # clamp(min=1.0) évite une division par zéro si tous les paramètres d'un lot sont masqués.
    param_loss = sq_err.sum() / batch["mask"].sum().clamp(min=1.0)
    return style_loss + param_weight * param_loss


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    desc: str = "",
) -> tuple[float, float]:
    """Une époque d'entraînement ou d'évaluation : retourne `(loss_moyenne, accuracy_style)`."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    progress = tqdm(loader, desc=desc or ("train" if training else "eval"), leave=False, unit="lot")
    with torch.set_grad_enabled(training):
        for batch in progress:
            front = batch["front"].to(device)
            back = batch["back"].to(device)
            batch_on_device = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            style_logits, param_pred = model(front, back)
            loss = compute_loss(style_logits, param_pred, batch_on_device)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            batch_n = len(batch["style"])
            total_loss += loss.item() * batch_n
            correct += int((style_logits.argmax(dim=1) == batch_on_device["style"]).sum().item())
            count += batch_n
            progress.set_postfix(
                loss=f"{total_loss / count:.4f}",
                acc=f"{correct / count:.1%}",
            )
    denom = max(count, 1)
    return total_loss / denom, correct / denom


def train(args: argparse.Namespace) -> None:
    """Boucle complète avec AdamW, scheduler cosinus, early stopping et sauvegarde du meilleur modèle."""
    if not args.index.is_file():
        raise FileNotFoundError(
            f"Index introuvable : {args.index}. "
            "Exécutez d'abord : uv run python -m src.data.build_index"
        )

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    root_dir = getattr(args, "root_dir", PROJECT_ROOT)
    loaders = build_loaders(args.index, root_dir, args.batch_size, args.limit)
    n_train = len(loaders["train"].dataset)
    n_val = len(loaders["val"].dataset)
    if n_train == 0 or n_val == 0:
        raise ValueError(
            f"Splits insuffisants dans {args.index} (train={n_train}, val={n_val}). "
            "Vérifiez que les datasets sont présents avant de générer l'index."
        )
    print(f"Exemples : train={n_train} val={n_val}")

    # Calculé une seule fois avant la boucle pour éviter de relire les JSON à chaque sauvegarde.
    ranges = param_ranges(loaders["train"].dataset)

    model = DualViewPantsNet(
        num_styles=len(STYLE_NAMES), num_params=len(PARAM_NAMES), pretrained=args.pretrained
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_val = float("inf")
    epochs_no_improve = 0
    patience = getattr(args, "patience", 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model,
            loaders["train"],
            device,
            optimizer,
            desc=f"Époque {epoch}/{args.epochs} [train]",
        )
        val_loss, val_acc = run_epoch(
            model,
            loaders["val"],
            device,
            None,
            desc=f"Époque {epoch}/{args.epochs} [eval]",
        )
        scheduler.step()
        print(
            f"Époque {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.1%} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.1%}"
        )

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "param_names": PARAM_NAMES,
                    "style_names": STYLE_NAMES,
                    "param_ranges": ranges,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                args.out,
            )
            print(f"  -> meilleur modèle sauvegardé : {args.out}")
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                print(f"Arrêt anticipé (early stopping) après {epoch} époques sans amélioration.")
                break


def parse_args() -> argparse.Namespace:
    """Arguments en ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraîne le modèle bi-vue PatternSewAI.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping (0 = désactivé).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pretrained",
        dest="pretrained",
        action="store_false",
        help="Désactive les poids ImageNet pré-entraînés (activés par défaut).",
    )
    parser.set_defaults(pretrained=True)
    parser.add_argument(
        "--limit", type=int, default=None, help="Ne garder que N exemples par split (test rapide)."
    )
    return parser.parse_args()


def main() -> None:
    """Point d'entrée CLI."""
    train(parse_args())


if __name__ == "__main__":
    main()
