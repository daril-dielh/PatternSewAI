"""Tests de cohérence pour l'indexation et le découpage des données."""

from __future__ import annotations

from pathlib import Path

from src.data.build_index import scan_datasets


def test_scan_datasets_has_no_split_leakage() -> None:
    """Vérifie qu'aucun identifiant de vêtement n'apparaît dans plusieurs splits."""
    root = Path(__file__).resolve().parents[1]
    samples = scan_datasets(root)
    if not samples:
        return

    splits_by_id: dict[str, set[str]] = {}
    for sample in samples:
        splits_by_id.setdefault(sample.garment_id, set()).add(sample.split)

    assert all(len(splits) == 1 for splits in splits_by_id.values())
