"""Indexation des pantalons et découpage train/val/test par identifiant de vêtement."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

DEFAULT_DATASETS: dict[str, str] = {
    "pants_straight_sides": "pants_straight_sides_1000",
    "wb_pants_straight": "wb_pants_straight_1500",
}


@dataclass(frozen=True)
class GarmentSample:
    """Représente un pantalon unique avec ses vues face/dos et son patron."""

    garment_id: str
    style: str
    front_image: str
    back_image: str
    specification: str
    split: str


def _is_valid_sample(front: Path, back: Path, spec: Path) -> bool:
    """Vérifie que les deux images PNG et le fichier specification.json sont lisibles."""
    try:
        for img_path in (front, back):
            with Image.open(img_path) as img:
                img.load()
        json.loads(spec.read_text(encoding="utf-8"))
    except (
        OSError,
        UnidentifiedImageError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        print(f"Échantillon ignoré (fichier corrompu : {front.parent.name}) -> {exc}")
        return False
    return True


def scan_datasets(
    root_dir: Path,
    datasets: dict[str, str] | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.0,
    verify_files: bool = False,
) -> list[GarmentSample]:
    """Parcourt les dossiers de datasets et attribue un split par ID (défaut : 80 % train / 20 % test)."""
    sources = datasets or DEFAULT_DATASETS
    raw_items: list[tuple[str, str, Path, Path, Path]] = []

    for style, folder_name in sources.items():
        dataset_path = root_dir / folder_name
        if not dataset_path.is_dir():
            continue

        for sample_dir in sorted(dataset_path.iterdir()):
            if not sample_dir.is_dir():
                continue
            gid = sample_dir.name
            front = sample_dir / f"{gid}_camera_front.png"
            back = sample_dir / f"{gid}_camera_back.png"
            spec = sample_dir / "specification.json"
            if not (front.is_file() and back.is_file() and spec.is_file()):
                continue
            if verify_files and not _is_valid_sample(front, back, spec):
                continue
            raw_items.append((gid, style, front, back, spec))

    rng = random.Random(seed)
    rng.shuffle(raw_items)

    total = len(raw_items)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    samples: list[GarmentSample] = []
    for idx, (gid, style, front, back, spec) in enumerate(raw_items):
        if idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"

        samples.append(
            GarmentSample(
                garment_id=gid,
                style=style,
                front_image=str(front.relative_to(root_dir)),
                back_image=str(back.relative_to(root_dir)),
                specification=str(spec.relative_to(root_dir)),
                split=split,
            )
        )
    return samples


def save_index(samples: list[GarmentSample], output_path: Path) -> None:
    """Enregistre l'index des échantillons au format JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(sample) for sample in samples]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    # verify_files=True écarte les images tronquées ou JSON invalides lors de l'indexation.
    records = scan_datasets(project_root, verify_files=True)
    out = project_root / "outputs" / "dataset_index.json"
    save_index(records, out)
    print(f"Index généré : {len(records)} pantalons -> {out}")
