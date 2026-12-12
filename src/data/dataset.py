"""Dataset PyTorch bi-vue (face et dos) pour la reconstruction de patrons."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


class PantsDataset(Dataset):
    """Charge une paire (image_face, image_dos) et les métadonnées de patron associées."""

    def __init__(
        self,
        index_path: Path,
        root_dir: Path,
        split: str = "train",
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform
        records = json.loads(index_path.read_text(encoding="utf-8"))
        self.samples = [item for item in records if item["split"] == split]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        # Fermeture explicite des fichiers image après conversion RGB (évite les fuites de descripteurs).
        with Image.open(self.root_dir / item["front_image"]) as img:
            front_img = img.convert("RGB")
        with Image.open(self.root_dir / item["back_image"]) as img:
            back_img = img.convert("RGB")
        spec = json.loads((self.root_dir / item["specification"]).read_text(encoding="utf-8"))

        if self.transform is not None:
            front_img = self.transform(front_img)
            back_img = self.transform(back_img)

        # `parameters` est conservé brut car certains styles (sans ceinture) omettent des clés.
        return {
            "garment_id": item["garment_id"],
            "style": item["style"],
            "front": front_img,
            "back": back_img,
            "parameters": spec.get("parameters", {}),
        }
