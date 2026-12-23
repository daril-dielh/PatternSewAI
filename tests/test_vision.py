"""Tests unitaires pour le module vision (modèle, masquage, perte et évaluation)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.vision.evaluate import evaluate_predictions
from src.vision.model import DualViewPantsNet
from src.vision.predict import predict_from_images
from src.vision.train import (
    PARAM_NAMES,
    STYLE_NAMES,
    collate_batch,
    compute_loss,
    parse_args,
    train,
)


def _write_synthetic_sample(
    root: Path,
    garment_id: str,
    style: str,
    split: str,
    params: dict[str, dict[str, object]],
) -> dict[str, str]:
    """Crée une paire d'images synthétiques et un specification.json minimal."""
    sample_dir = root / style / garment_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    front_rel = f"{style}/{garment_id}/{garment_id}_camera_front.png"
    back_rel = f"{style}/{garment_id}/{garment_id}_camera_back.png"
    spec_rel = f"{style}/{garment_id}/specification.json"

    Image.new("RGB", (32, 32), color=(120, 140, 160)).save(root / front_rel)
    Image.new("RGB", (32, 32), color=(100, 120, 140)).save(root / back_rel)
    (root / spec_rel).write_text(json.dumps({"parameters": params}), encoding="utf-8")
    return {
        "garment_id": garment_id,
        "style": style,
        "front_image": front_rel,
        "back_image": back_rel,
        "specification": spec_rel,
        "split": split,
    }


def test_dual_view_model_output_shapes() -> None:
    """Vérifie les dimensions des sorties style et paramètres du modèle bi-vue."""
    model = DualViewPantsNet(num_styles=2, num_params=5, pretrained=False)
    front = torch.zeros(2, 3, 224, 224)
    back = torch.zeros(2, 3, 224, 224)
    style_logits, param_pred = model(front, back)
    assert style_logits.shape == (2, 2)
    assert param_pred.shape == (2, 5)


def test_collate_batch_masks_missing_waistband_params() -> None:
    """Vérifie le masquage à 0 pour les paramètres absents (sans ceinture)."""
    batch = [
        {
            "garment_id": "no_wb",
            "style": "pants_straight_sides",
            "front": torch.zeros(3, 224, 224),
            "back": torch.zeros(3, 224, 224),
            "parameters": {
                "length": {"value": 0.9, "range": [0.8, 1.0]},
                "crotch_depth": {"value": 0.5, "range": [0.4, 0.6]},
                "low_wideness": {"value": 0.1, "range": [0.0, 0.2]},
            },
        },
        {
            "garment_id": "with_wb",
            "style": "wb_pants_straight",
            "front": torch.zeros(3, 224, 224),
            "back": torch.zeros(3, 224, 224),
            "parameters": {
                "length": {"value": 1.0, "range": [0.8, 1.0]},
                "crotch_depth": {"value": 0.4, "range": [0.4, 0.6]},
                "low_wideness": {"value": 0.2, "range": [0.0, 0.2]},
                "wideness": {"value": 1.2, "range": [1.0, 1.4]},
                "wb_thickness": {"value": 0.05, "range": [0.0, 0.1]},
            },
        },
    ]

    collated = collate_batch(batch)
    assert collated["style"].tolist() == [0, 1]
    assert collated["mask"][0].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert collated["mask"][1].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert pytest.approx(collated["targets"][0, 0].item()) == 0.5
    assert collated["targets"][0, 3].item() == 0.0


def test_compute_loss_ignores_masked_entries() -> None:
    """Confirme que la perte ne pénalise pas les erreurs sur les paramètres masqués."""
    style_logits = torch.tensor([[5.0, -5.0]])
    batch = {
        "style": torch.tensor([0]),
        "targets": torch.tensor([[0.5, 0.5, 0.5, 0.0, 0.0]]),
        "mask": torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]),
    }
    pred_a = torch.tensor([[0.5, 0.5, 0.5, 0.0, 0.0]])
    pred_b = torch.tensor([[0.5, 0.5, 0.5, 99.0, -42.0]])
    loss_a = compute_loss(style_logits, pred_a, batch)
    loss_b = compute_loss(style_logits, pred_b, batch)
    assert torch.isclose(loss_a, loss_b)


def test_train_raises_if_index_missing(tmp_path: Path) -> None:
    """Vérifie qu'une erreur explicite est levée si l'index n'existe pas."""
    args = argparse.Namespace(
        index=tmp_path / "missing.json",
        out=tmp_path / "model.pt",
        epochs=1,
        batch_size=2,
        lr=1e-4,
        seed=42,
        pretrained=False,
        limit=None,
    )
    with pytest.raises(FileNotFoundError):
        train(args)


def test_evaluate_predictions_on_synthetic_checkpoint(tmp_path: Path) -> None:
    """Vérifie le calcul des métriques MAE/RMSE et accuracy sur données synthétiques."""
    records = [
        _write_synthetic_sample(
            tmp_path,
            "g_no_wb",
            "pants_straight_sides",
            "test",
            {
                "length": {"value": 0.9, "range": [0.8, 1.0]},
                "crotch_depth": {"value": 0.5, "range": [0.4, 0.6]},
                "low_wideness": {"value": 0.1, "range": [0.0, 0.2]},
            },
        ),
        _write_synthetic_sample(
            tmp_path,
            "g_with_wb",
            "wb_pants_straight",
            "test",
            {
                "length": {"value": 1.0, "range": [0.8, 1.0]},
                "crotch_depth": {"value": 0.4, "range": [0.4, 0.6]},
                "low_wideness": {"value": 0.2, "range": [0.0, 0.2]},
                "wideness": {"value": 1.2, "range": [1.0, 1.4]},
                "wb_thickness": {"value": 0.05, "range": [0.0, 0.1]},
            },
        ),
    ]
    index_path = tmp_path / "dataset_index.json"
    index_path.write_text(json.dumps(records), encoding="utf-8")

    model = DualViewPantsNet(num_styles=len(STYLE_NAMES), num_params=len(PARAM_NAMES))
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "param_names": PARAM_NAMES,
            "style_names": STYLE_NAMES,
            "param_ranges": {
                "length": [0.8, 1.0],
                "crotch_depth": [0.4, 0.6],
                "low_wideness": [0.0, 0.2],
                "wideness": [1.0, 1.4],
                "wb_thickness": [0.0, 0.1],
            },
            "epoch": 1,
            "val_loss": 0.5,
        },
        ckpt_path,
    )

    metrics = evaluate_predictions(
        checkpoint_path=ckpt_path,
        index_path=index_path,
        split="test",
        batch_size=2,
        root_dir=tmp_path,
    )
    assert metrics["n_samples"] == 2.0
    assert 0.0 <= metrics["style_accuracy"] <= 1.0
    for name in PARAM_NAMES:
        assert f"{name}_mae" in metrics
        assert f"{name}_rmse" in metrics
        assert metrics[f"{name}_rmse"] + 1e-6 >= metrics[f"{name}_mae"] >= 0.0


def test_predict_from_images_checkpoint_and_fallback(tmp_path: Path) -> None:
    """Vérifie predict_from_images avec checkpoint synthétique, erreur et fallback."""
    front = tmp_path / "front.png"
    back = tmp_path / "back.png"
    Image.new("RGB", (32, 32), color=(80, 90, 100)).save(front)
    Image.new("RGB", (32, 32), color=(90, 100, 110)).save(back)

    missing_ckpt = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        predict_from_images(front, back, missing_ckpt)

    fallback = predict_from_images(front, back, missing_ckpt, allow_fallback=True)
    assert fallback["mode"] == "fallback"
    assert fallback["style"] in STYLE_NAMES

    model = DualViewPantsNet(num_styles=len(STYLE_NAMES), num_params=len(PARAM_NAMES))
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "param_names": PARAM_NAMES,
            "style_names": STYLE_NAMES,
            "param_ranges": {name: [0.0, 1.0] for name in PARAM_NAMES},
        },
        ckpt_path,
    )
    pred = predict_from_images(front, back, ckpt_path)
    assert pred["mode"] == "model"
    assert pred["style"] in STYLE_NAMES
    assert 0.0 <= pred["confidence"] <= 1.0
    if pred["style"] == "pants_straight_sides":
        assert set(pred["parameters"]) == {"length", "crotch_depth", "low_wideness"}
    else:
        assert set(pred["parameters"]) == set(PARAM_NAMES)


def test_train_parse_args_defaults_without_cli_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie que l'entraînement sans argument utilise les réglages complets par défaut."""
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = parse_args()
    assert args.pretrained is True
    assert args.epochs == 15
    assert args.patience == 4
    assert args.batch_size == 16
    assert args.report_dir.name == "outputs"


def test_train_saves_curves_history_and_test_metrics(tmp_path: Path) -> None:
    """Vérifie que l'entraînement génère l'historique, les courbes PNG et les métriques test."""
    params_no_wb = {
        "length": {"value": 0.9, "range": [0.8, 1.0]},
        "crotch_depth": {"value": 0.5, "range": [0.4, 0.6]},
        "low_wideness": {"value": 0.1, "range": [0.0, 0.2]},
    }
    params_with_wb = {
        "length": {"value": 1.0, "range": [0.8, 1.0]},
        "crotch_depth": {"value": 0.4, "range": [0.4, 0.6]},
        "low_wideness": {"value": 0.2, "range": [0.0, 0.2]},
        "wideness": {"value": 1.2, "range": [1.0, 1.4]},
        "wb_thickness": {"value": 0.05, "range": [0.0, 0.1]},
    }
    records = [
        _write_synthetic_sample(tmp_path, "tr_1", "pants_straight_sides", "train", params_no_wb),
        _write_synthetic_sample(tmp_path, "tr_2", "wb_pants_straight", "train", params_with_wb),
        _write_synthetic_sample(tmp_path, "va_1", "pants_straight_sides", "val", params_no_wb),
        _write_synthetic_sample(tmp_path, "te_1", "wb_pants_straight", "test", params_with_wb),
    ]
    index_path = tmp_path / "dataset_index.json"
    index_path.write_text(json.dumps(records), encoding="utf-8")

    ckpt_path = tmp_path / "checkpoints" / "model.pt"
    report_dir = tmp_path / "reports"
    args = argparse.Namespace(
        index=index_path,
        out=ckpt_path,
        report_dir=report_dir,
        root_dir=tmp_path,
        epochs=2,
        patience=2,
        batch_size=2,
        lr=1e-4,
        seed=42,
        pretrained=False,
        limit=None,
    )
    train(args)

    history_path = report_dir / "training_history.json"
    curves_path = report_dir / "learning_curves.png"
    test_metrics_path = report_dir / "test_metrics.json"
    assert ckpt_path.is_file()
    assert history_path.is_file()
    assert curves_path.is_file() and curves_path.stat().st_size > 0
    assert test_metrics_path.is_file()

    history_data = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history_data["history"]) == 2
    assert 1 <= history_data["best_epoch"] <= 2

    test_data = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    assert test_data["split"] == "test"
    assert "style_accuracy" in test_data["metrics"]
    assert test_data["metrics"]["n_samples"] == 1.0
