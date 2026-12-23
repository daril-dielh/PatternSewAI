# PatternSewAI — Prototype Pantalons

Reconstruction et personnalisation automatiques de patrons de couture 2D à partir de deux vues (face et dos) d'un pantalon et des mensurations de l'utilisateur.

## Périmètre du Prototype v1
- **Catégorie** : pantalons uniquement (`pants_straight_sides_1000`, `wb_pants_straight_1500`).
- **Entrées** : photo/vue de face + photo/vue de dos + mensurations corporelles.
- **Sorties** : pièces de patron 2D reconstruites et personnalisées (`SVG`, `PDF`, `DXF`).

---

## Guide complet étape par étape (du setup jusqu'à Streamlit)

### Étape 1 — Prérequis et installation de l'environnement (`uv`)

Ce projet utilise **`uv`** pour gérer Python (`.python-version` → `3.11`), le verrouillage des dépendances (`pyproject.toml` + `uv.lock`) et l'environnement virtuel (`.venv`).

```bash
# 1. Installer uv (si absent)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Créer le .venv et installer les dépendances exactes
#    (UV_LINK_MODE=copy est recommandé sous WSL quand le projet est sur /mnt/c)
UV_LINK_MODE=copy uv sync
```

> **Notes environnement (WSL / CPU)**
> - Si aucun GPU NVIDIA n'est disponible (`torch.cuda.is_available() == False`), l'entraînement et l'évaluation s'exécutent automatiquement sur CPU.
> - Surveillez l'espace disque disponible (les dépendances PyTorch occupent plusieurs Gio dans `.venv/`).

---

### Étape 2 — Placer les datasets locaux

Placez les dossiers de données à la racine du dépôt (ils sont ignorés par Git dans `.gitignore`) :
- `pants_straight_sides_1000/` : 1 000 pantalons droits **sans ceinture** (paramètres : `length`, `crotch_depth`, `low_wideness`).
- `wb_pants_straight_1500/` : 1 500 pantalons droits **avec ceinture** (paramètres : `length`, `crotch_depth`, `low_wideness`, `wideness`, `wb_thickness`).

Chaque sous-dossier `<garment_id>/` doit contenir :
- `<garment_id>_camera_front.png`
- `<garment_id>_camera_back.png`
- `specification.json`

---

### Étape 3 — Générer l'index et le découpage `train` / `val` / `test` (70 % / 10 % / 20 %)

Cette commande scanne les deux datasets, vérifie l'intégrité des images PNG et des fichiers `specification.json` (les échantillons corrompus ou tronqués sont ignorés avec un avertissement), attribue un split déterministe par identifiant de vêtement (**70 % `train`**, **10 % `val`**, **20 % `test`**, `seed=42`, sans fuite entre splits) et crée `outputs/dataset_index.json` :

```bash
uv run python -m src.data.build_index
```

Sortie attendue :
- `outputs/dataset_index.json` (ignoré par Git).

---

### Étape 4 — Entraîner le modèle bi-vue (`DualViewPantsNet`)

Le modèle (`src/vision/model.py`) utilise un encodeur ResNet18 partagé pour les vues face et dos, puis prédit simultanément le style du pantalon (classification) et jusqu'à 5 paramètres géométriques (régression avec masquage des paramètres absents de ceinture).

#### Option A — Entraînement complet (aucun argument requis)
```bash
uv run python -m src.vision.train
```
*(Utilise par défaut `ResNet18` pré-entraîné ImageNet, augmentations de données, `AdamW` + scheduler cosinus, `--epochs 15`, `--patience 4`, `--batch-size 16`.)*

#### Option B — Test rapide sur un petit lot (`--limit`)
```bash
uv run python -m src.vision.train --epochs 2 --batch-size 4 --limit 16 --no-pretrained
```

Principales options disponibles (`src/vision/train.py`) :
- `--index` : chemin de l'index JSON (défaut : `outputs/dataset_index.json`)
- `--out` : chemin du checkpoint de sortie (défaut : `checkpoints/dual_view_pants.pt`)
- `--report-dir` : dossier des rapports générés (défaut : `outputs/`)
- `--epochs` : nombre maximal d'époques (défaut : `15`, avec `AdamW` + scheduler cosinus)
- `--patience` : arrêt anticipé si la perte de validation ne s'améliore plus pendant N époques (défaut : `4`, `0` pour désactiver)
- `--batch-size` : taille des lots (défaut : `16`)
- `--lr` : taux d'apprentissage AdamW (défaut : `1e-4`)
- `--seed` : graine aléatoire (défaut : `42`)
- `--no-pretrained` : désactive les poids ImageNet (activés par défaut)
- `--limit` : limite le nombre d'exemples par split (utile pour tester rapidement)

Sorties :
- `checkpoints/dual_view_pants.pt` (meilleur modèle selon la perte de validation, incluant les poids et les `param_ranges` nécessaires à la dé-normalisation).
- `outputs/training_history.json` (historique par époque `train`/`val`).
- `outputs/learning_curves.png` (courbes de perte et d'exactitude avec repère du meilleur modèle).
- `outputs/test_metrics.json` (métriques finales évaluées sur le split `test` avec le meilleur checkpoint).

---

### Étape 5 — Évaluer le modèle entraîné

Calcule l'exactitude sur le style (`style_accuracy`) ainsi que la `MAE` et la `RMSE` de chaque paramètre dans son unité d'origine (uniquement sur les échantillons où le paramètre est présent) :

```bash
uv run python -m src.vision.evaluate --split test
```

Options disponibles (`src/vision/evaluate.py`) :
- `--checkpoint` : chemin du checkpoint (défaut : `checkpoints/dual_view_pants.pt`)
- `--index` : chemin de l'index JSON (défaut : `outputs/dataset_index.json`)
- `--split` : split à évaluer parmi `train`, `val`, `test` (défaut : `test`)
- `--limit` : limite le nombre d'exemples évalués

---

### Étape 6 — Tester l'inférence sur une paire d'images (CLI)

Une fois `checkpoints/dual_view_pants.pt` généré, vous pouvez tester une prédiction directe sur deux vues :

```bash
uv run python -m src.vision.predict \
  --front pants_straight_sides_1000/pants_straight_sides_02LK7BEVSJ/pants_straight_sides_02LK7BEVSJ_camera_front.png \
  --back pants_straight_sides_1000/pants_straight_sides_02LK7BEVSJ/pants_straight_sides_02LK7BEVSJ_camera_back.png
```

---

### Étape 7 — Exécuter les tests et vérifier la conformité du code

Les tests fonctionnent même sans les datasets complets (ils utilisent des données synthétiques, et vérifient les données réelles si elles sont présentes) :

```bash
# Suite de tests unitaires et d'intégration
uv run pytest -v

# Vérification du linter
uv run ruff check .

# Vérification du formatage
uv run ruff format --check .
```

Tests couverts dans `tests/` :
- `tests/test_data.py` : absence de fuite d'ID entre splits (`train`/`val`/`test`) et filtrage des images corrompues.
- `tests/test_vision.py` : dimensions du modèle, masquage de `wideness`/`wb_thickness`, perte masquée, gardes d'erreur, calcul `MAE`/`RMSE` et `predict_from_images`.
- `tests/test_geometry.py` : construction des polygones Shapely, générateur paramétrique 2D (avec/sans ceinture), marge de couture, exports `SVG`, `DXF` (calques par pièce) et `PDF`.
- `tests/test_api.py` : endpoints `GET /health`, `POST /reconstruct`, `GET /exports/{job_id}/{fmt}` et rejet d'images invalides.

---

### Étape 8 — Lancer l'API FastAPI (optionnel)

```bash
uv run uvicorn src.api.main:app --reload
```

- Vérification de santé : `GET http://127.0.0.1:8000/health` → `{"status": "ok", "prototype": "pants-v1"}`
- Documentation interactive Swagger : `http://127.0.0.1:8000/docs`
- Endpoint de reconstruction : `POST /reconstruct` (reçoit `front_image`, `back_image`, les 7 mensurations + `ease_cm`, `seam_allowance_cm`, `allow_fallback`, puis génère et expose les exports via `GET /exports/{job_id}/{svg|pdf|dxf}`).

---

### Étape 9 — Lancer et utiliser la page Streamlit

1. **Démarrer le serveur Streamlit** depuis la racine du projet :
   ```bash
   uv run streamlit run app/streamlit_app.py
   ```
2. **Ouvrir l'interface** dans votre navigateur à l'adresse affichée dans le terminal (par défaut `http://localhost:8501`).
3. **Importer les deux vues du pantalon** :
   - Dans la colonne de gauche (**Photo vue de face**), chargez l'image de face (`.png`, `.jpg` ou `.jpeg`).
   - Dans la colonne de droite (**Photo vue de dos**), chargez l'image de dos (`.png`, `.jpg` ou `.jpeg`).
   - Un aperçu de chaque photo s'affiche automatiquement.
4. **Saisir les mensurations corporelles et options de coupe (en cm)** :
   - **Tour de taille** (`40` à `160` cm, défaut `76.0`)
   - **Tour de bassin** (`60` à `180` cm, défaut `98.0`)
   - **Tour de cuisse** (`30` à `100` cm, défaut `58.0`)
   - **Tour de bas** (`20` à `90` cm, défaut `40.0`)
   - **Longueur latérale** (`60` à `140` cm, défaut `102.0`)
   - **Entrejambe** (`45` à `110` cm, défaut `76.0`)
   - **Hauteur de fourche** (`15` à `45` cm, défaut `26.0`)
   - **Aisance** (`0` à `20` cm, défaut `2.0`) et **Marge de couture** (`0` à `5` cm, défaut `1.0`).
   - **Mode démo si checkpoint absent** : activé automatiquement si `checkpoints/dual_view_pants.pt` n'existe pas encore (décochez-le ou entraînez le modèle pour utiliser la vraie inférence).
5. **Cliquer sur « Générer le patron »** :
   - Le style prédit (`pants_straight_sides` ou `wb_pants_straight`), la confiance, les paramètres et les dimensions (cm / cm²) de chaque pièce (`Lfront`, `Rfront`, `Lback`, `Rback`, + `wb_front`/`wb_back` si ceinture) s'affichent.
   - Une figure 2D montre toutes les pièces reconstruites avec marges de couture.
   - Trois boutons permettent de télécharger directement le patron personnalisé aux formats **SVG**, **PDF** et **DXF**.

---

## Architecture du dépôt
- `src/data/` : indexation des pantalons (`build_index.py`), split `train/val/test` par ID vêtement, `Dataset` PyTorch (`dataset.py`), prétraitements (`transforms.py`).
- `src/vision/` : modèle bi-vue (`model.py`), entraînement (`train.py`), évaluation (`evaluate.py`), inférence (`predict.py`).
- `src/geometry/` : lecture de `specification.json` (`parser.py`), reconstruction 2D (`builder.py`, `parametric.py`), personnalisation par mensurations (`personalize.py`), export `SVG`/`PDF`/`DXF` (`exporter.py`).
- `src/pipeline.py` : orchestration complète vision → géométrie paramétrique → exports.
- `src/api/` : API FastAPI (`main.py`, `schemas.py`).
- `app/` : interface web Streamlit (`streamlit_app.py`).
- `tests/` : tests unitaires et d'intégration (`pytest`).
