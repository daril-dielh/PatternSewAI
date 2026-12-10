# PatternSewAI — Prototype Pantalons

Reconstruction et personnalisation automatiques de patrons de couture 2D à partir de deux vues (face et dos) d'un pantalon et des mensurations de l'utilisateur.

## Périmètre du Prototype v1
- **Catégorie** : pantalons uniquement (`pants_straight_sides_1000`, `wb_pants_straight_1500`).
- **Entrées** : photo/vue de face + photo/vue de dos + mensurations corporelles.
- **Sorties** : pièces de patron 2D reconstruites et personnalisées (`SVG`, `PDF`, `DXF`).

## Environnement WSL Ubuntu avec `uv`

Ce projet utilise **`uv`** pour le versionnage Python (`.python-version` → `3.11`), le verrouillage des dépendances (`pyproject.toml` + `uv.lock`) et l'environnement virtuel (`.venv`).

### Installation (dans WSL Ubuntu)
```bash
# 1. Installer uv (si absent)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Créer le .venv et installer les dépendances exactes
#    (UV_LINK_MODE=copy : requis/particulièrement adapté quand le projet est
#     sur /mnt/c, le cache uv étant sur le système de fichiers Linux/WSL)
UV_LINK_MODE=copy uv sync
```

> **Notes environnement (constatées sur cette machine)**
> - Aucun GPU NVIDIA détecté dans WSL (`torch.cuda.is_available() == False`, CPU Intel i9) : l'entraînement se fera sur CPU. Les wheels CUDA de PyTorch (~5 Gio sur les ~6,1 Gio du `.venv`) peuvent être remplacés par un build CPU-only si l'espace disque est contraint.
> - Le projet étant sur le disque Windows (`/mnt/c`, ~28 Gio libres après installation), surveiller l'espace disque.

### Commandes utiles
```bash
# Lancer les tests
uv run pytest

# Vérifier le style du code
uv run ruff check .

# Lancer l'API FastAPI
uv run uvicorn src.api.main:app --reload

# Lancer l'interface Streamlit
uv run streamlit run app/streamlit_app.py
```

## Datasets locaux (non suivis par Git)
Placez les dossiers de données à la racine du dépôt :
- `pants_straight_sides_1000/` (1 000 pantalons droits sans ceinture)
- `wb_pants_straight_1500/` (1 500 pantalons droits avec ceinture)

## Architecture du dépôt
- `src/data/` : indexation des pantalons, split `train/val/test` par ID vêtement, `Dataset` PyTorch.
- `src/vision/` : modèle bi-vue (face + dos), entraînement, évaluation et prédiction.
- `src/geometry/` : lecture de `specification.json`, reconstruction 2D, personnalisation par mensurations, export SVG/PDF/DXF.
- `src/api/` : API FastAPI reliant la prédiction et le moteur géométrique.
- `app/` : interface web Streamlit pour la démonstration.
- `tests/` : tests unitaires et d'intégration (`pytest`).
