"""Indexation des pantalons et découpage train/val/test par identifiant de vêtement."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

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
        tqdm.write(f"Échantillon ignoré (fichier corrompu : {front.parent.name}) -> {exc}")
        return False
    return True


def scan_datasets(
    root_dir: Path,
    datasets: dict[str, str] | None = None,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    verify_files: bool = False,
) -> list[GarmentSample]:
    """Parcourt les dossiers de datasets et attribue un split par ID (défaut : 70 % train / 10 % val / 20 % test)."""
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError(
            "Ratios de découpage invalides : il faut train_ratio > 0, val_ratio > 0 "
            "et train_ratio + val_ratio < 1.0."
        )
    sources = datasets or DEFAULT_DATASETS
    raw_items: list[tuple[str, str, Path, Path, Path]] = []

    for style, folder_name in sources.items():
        dataset_path = root_dir / folder_name
        if not dataset_path.is_dir():
            continue

        sample_dirs = [p for p in sorted(dataset_path.iterdir()) if p.is_dir()]
        skipped = 0
        progress = tqdm(
            sample_dirs,
            desc=f"Indexation [{style}]",
            unit="vêtement",
        )
        for sample_dir in progress:
            gid = sample_dir.name
            front = sample_dir / f"{gid}_camera_front.png"
            back = sample_dir / f"{gid}_camera_back.png"
            spec = sample_dir / "specification.json"
            if not (front.is_file() and back.is_file() and spec.is_file()):
                skipped += 1
                progress.set_postfix(valides=len(raw_items), ignores=skipped)
                continue
            if verify_files and not _is_valid_sample(front, back, spec):
                skipped += 1
                progress.set_postfix(valides=len(raw_items), ignores=skipped)
                continue
            raw_items.append((gid, style, front, back, spec))
            progress.set_postfix(valides=len(raw_items), ignores=skipped)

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
    n_train = sum(1 for r in records if r.split == "train")
    n_val = sum(1 for r in records if r.split == "val")
    n_test = sum(1 for r in records if r.split == "test")
    print(
        f"Index généré : {len(records)} pantalons "
        f"(train={n_train}, val={n_val}, test={n_test}) -> {out}"
    )
