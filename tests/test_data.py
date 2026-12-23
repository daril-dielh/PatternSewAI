"""Tests de cohérence pour l'indexation et le découpage des données."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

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
    if len(samples) >= 10:
        n_train = sum(1 for s in samples if s.split == "train")
        n_val = sum(1 for s in samples if s.split == "val")
        n_test = sum(1 for s in samples if s.split == "test")
        assert n_train == int(len(samples) * 0.7)
        assert n_val == int(len(samples) * 0.1)
        assert n_train + n_val + n_test == len(samples)


def test_scan_datasets_skips_corrupted_images_when_verified(tmp_path: Path) -> None:
    """Vérifie que verify_files=True ignore les images PNG corrompues/tronquées."""
    ds_dir = tmp_path / "pants_straight_sides_1000"
    good = ds_dir / "g_ok"
    bad = ds_dir / "g_bad"
    good.mkdir(parents=True)
    bad.mkdir(parents=True)

    for folder, gid in ((good, "g_ok"), (bad, "g_bad")):
        Image.new("RGB", (8, 8)).save(folder / f"{gid}_camera_front.png")
        Image.new("RGB", (8, 8)).save(folder / f"{gid}_camera_back.png")
        (folder / "specification.json").write_text(json.dumps({"parameters": {}}), encoding="utf-8")

    # Corrompt volontairement la vue de face de g_bad.
    (bad / "g_bad_camera_front.png").write_bytes(b"not-a-valid-png")

    samples = scan_datasets(
        tmp_path,
        datasets={"pants_straight_sides": "pants_straight_sides_1000"},
        verify_files=True,
    )
    assert [s.garment_id for s in samples] == ["g_ok"]
