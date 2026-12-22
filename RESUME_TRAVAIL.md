# Guide complet & Résumé détaillé du projet — PatternSewAI

Ce document explique **tout** ce qui a été construit, corrigé, testé et configuré dans **PatternSewAI**, du début jusqu'à la version actuelle. Chaque terme technique est expliqué simplement, sans rien omettre.

---

## 1. L'idée du projet (en termes simples)

Imaginez que vous prenez deux photos d'un pantalon ou d'un short posé bien à plat sur une table (une photo de **face**, une photo de **dos**), et que vous entrez vos **mensurations** (tour de taille, de hanches, de cuisse, longueur, etc.).

Le logiciel fait alors deux choses :
1. **Il « regarde » les photos grâce à une intelligence artificielle (IA)** pour comprendre de quel vêtement il s'agit :
   - Est-ce un modèle **avec ceinture** ou **sans ceinture** ?
   - Est-ce un **short**, un **bermuda** ou un **pantalon long** ?
   - Est-il plutôt **ajusté**, **droit** ou **évasé/large** ?
2. **Il dessine ensuite le patron de couture à votre taille réelle (en centimètres)** grâce à des règles de géométrie mathématique, puis vous permet de le télécharger en **SVG**, **PDF** ou **DXF**.

> **Pourquoi ne pas demander directement à l'IA de dessiner le patron ?**
> Parce qu'une IA qui génère directement des lignes ou des points risque de tracer des pièces tordues, asymétriques ou impossibles à assembler. En séparant **l'observation visuelle (IA)** et **le dessin géométrique (règles mathématiques)**, on garantit des pièces propres, symétriques et exactement à vos mesures.

---

## 2. Environnement technique et outils utilisés

- **Python 3.11 + `uv`** : `uv` est un gestionnaire moderne qui installe exactement les mêmes versions de bibliothèques sur n'importe quel ordinateur (via `pyproject.toml` et `uv.lock`) dans un dossier isolé `.venv/`.
- **WSL (Windows Subsystem for Linux) sur CPU** : le projet tourne sous Linux dans WSL sans carte graphique dédiée (`cuda: False`). Tous les calculs d'entraînement et d'inférence sont donc configurés pour fonctionner de manière fiable sur processeur (`Intel Core i7-1255U`), avec `num_workers=0` (chargement des images sur un seul processus pour éviter les blocages sous WSL).
- **`.gitignore`** : fichier indiquant à Git ce qu'il **ne faut pas** envoyer sur le dépôt (les gros datasets de plusieurs gigaoctets, les archives `.zip`, les modèles entraînés `checkpoints/`, les fichiers générés `outputs/`, et l'environnement `.venv/`).
- **`ruff` (vérificateur de style et de formatage)** : outil automatique qui vérifie que le code respecte les bonnes pratiques (pas de variables inutilisées, pas d'erreurs silencieuses, lignes de 100 caractères maximum, mise en forme uniforme).
- **`pytest` (batterie de tests automatisés)** : vérifie en quelques secondes que chaque partie du projet fonctionne encore après une modification.

---

## 3. Ce qui a été fait sur les données (et les problèmes résolus)

### A. Les deux jeux de données utilisés
1. **`pants_straight_sides_1000`** : des pantalons/shorts droits **sans ceinture** (4 pièces : devant gauche `Lfront`, devant droit `Rfront`, dos gauche `Lback`, dos droit `Rback`). Ils possèdent **3 paramètres** : longueur (`length`), hauteur de fourche (`crotch_depth`) et largeur du bas (`low_wideness`).
2. **`wb_pants_straight_1500`** : des pantalons/shorts droits **avec ceinture** (6 pièces : les 4 jambes + ceinture devant `wb_front` et ceinture dos `wb_back`). Ils possèdent **5 paramètres** : les 3 précédents + largeur générale (`wideness`) et épaisseur de la ceinture (`wb_thickness`).

### B. Problème de fichiers corrompus découvert et réparé
Lors du premier essai d'entraînement, le programme a planté avec l'erreur `OSError: Truncated File Read` (fichier image coupé en plein milieu).
- **Cause trouvée** : l'archive `pants_straight_sides_1000.zip` contenait une erreur de compression (`Error -3 while decompressing data: invalid code lengths set`). La décompression classique (`unzip`) s'était arrêtée après seulement 196 dossiers sur 1 000, en laissant 4 dossiers avec des images PNG incomplètes.
- **Réparation effectuée** :
  1. Extraction ciblée en Python de toutes les entrées encore saines dans `pants_straight_sides_1000.zip` : **995 vêtements valides** ont été récupérés (et seulement 5 corrompus écartés). Avec les **1 500** vêtements intacts de `wb_pants_straight_1500`, le total atteint **2 495 vêtements valides**.
  2. Renforcement de `src/data/build_index.py` : lors de la création de l'index, chaque image PNG est réellement ouverte et chargée en mémoire (`img.load()`) et chaque `specification.json` est décodé. Si un fichier est abîmé, il est ignoré avec un message d'avertissement au lieu de faire planter l'entraînement plus tard.
  3. Fermeture propre des images (`with Image.open(...)`) dans `src/data/dataset.py` pour éviter de saturer la mémoire ou le nombre de fichiers ouverts.

### C. Découpage `80 % entraînement / 20 % test` sans fuite de données
- `src/data/build_index.py` génère `outputs/dataset_index.json`.
- **« Sans fuite »** (*no split leakage*) signifie qu'un vêtement (sa vue de face, sa vue de dos et ses mesures) est soit entièrement dans l'entraînement (**80 %**, soit **1 996** vêtements), soit entièrement dans le test (**20 %**, soit **499** vêtements). L'IA ne peut donc jamais tricher en reconnaissant un pantalon déjà vu.
- Le mélange utilise une graine fixe (`seed=42`) pour que le découpage soit toujours reproductible à l'identique.

---

## 4. Comment fonctionne l'Intelligence Artificielle (`src/vision/`)

### A. Préparation des images (`src/data/transforms.py`)
- Toutes les images sont redimensionnées en carrés de **224 × 224 pixels**.
- Leurs couleurs sont normalisées avec les moyennes et écarts-types d'ImageNet (une grande base d'images sur laquelle le modèle de base a déjà appris à reconnaître des formes).
- Pendant l'entraînement uniquement (`build_train_transforms`), on applique de légères déformations aléatoires (**Data Augmentation**) :
  - **`ColorJitter`** : change un peu la luminosité, le contraste et les couleurs (pour que le modèle résiste à un éclairage plus sombre ou plus chaud).
  - **`RandomAffine`** : tourne légèrement l'image (±6°), la décale (±4 %) ou zoome légèrement (`0.94` à `1.06`) pour simuler une photo prise pas tout à fait droite.

### B. Le réseau de neurones `DualViewPantsNet` (`src/vision/model.py`)
- **Encodeur siamois (`ResNet18`)** : « siamois » veut dire que la photo de **face** et la photo de **dos** traversent exactement le **même** réseau de vision (`ResNet18`, dont on a retiré la dernière couche de classification d'objets). Chaque photo est résumée en une liste de **512 nombres** (ses caractéristiques visuelles).
- **Fusion** : les deux listes de 512 nombres sont collées bout à bout (**1 024 nombres**), puis compressées à **256 nombres** via une couche linéaire, une fonction d'activation `ReLU` (qui met les valeurs négatives à zéro) et un `Dropout(0.2)` (qui désactive aléatoirement 20 % des neurones pendant l'entraînement pour éviter le par-cœur).
- **Double tête de sortie** :
  1. **Tête de style (`style_head`)** : donne 2 scores (avec ceinture vs sans ceinture).
  2. **Tête de paramètres (`param_head`)** : prédit les 5 mesures stylistiques normalisées entre 0 et 1.

### C. L'entraînement et ses astuces (`src/vision/train.py`)
- **Lancement sans argument** : `uv run python -m src.vision.train` utilise automatiquement les meilleurs réglages par défaut (`pretrained=True`, `epochs=15`, `patience=4`, `batch_size=16`, `lr=1e-4`).
- **Normalisation Min-Max par style** : chaque paramètre est ramené entre `0` et `1` grâce à son intervalle `[min, max]` d'origine. Nous avons corrigé un piège important : `low_wideness` n'a pas la même échelle dans les deux datasets (`[-18, 10]` en cm pour les pantalons sans ceinture, contre `[0.4, 1.2]` en ratio pour ceux avec ceinture). Les intervalles sont désormais enregistrés **par style**, tout en gardant la compatibilité avec l'ancien format (`resolve_param_range`).
- **Perte masquée (Masked Loss)** : comme les pantalons sans ceinture n'ont pas `wideness` ni `wb_thickness`, on multiplie l'erreur sur ces colonnes par un **masque = 0**. L'IA n'est donc jamais punie pour des valeurs qui n'existent pas, et une sécurité `clamp(min=1.0)` empêche toute division par zéro si un lot entier n'avait aucun paramètre actif.
- **Optimiseur `AdamW` + `CosineAnnealingLR`** : ajuste les poids du réseau en réduisant progressivement la vitesse d'apprentissage selon une courbe en cosinus pour affiner la précision en fin d'entraînement.
- **Early Stopping (`patience=4`)** : si l'erreur sur le jeu de test/validation ne s'améliore plus pendant 4 époques d'affilée, l'entraînement s'arrête tout seul pour éviter le surapprentissage (par-cœur) et le gaspillage de temps.
- **Barre de progression `tqdm`** : affiche en direct l'avancement lot par lot (`%`, temps restant estimé, perte `loss` et exactitude `acc`).
- **Sauvegarde** : seul le meilleur modèle (`checkpoints/dual_view_pants.pt`) est enregistré avec ses poids et ses dictionnaires de normalisation (`weights_only=False` à la relecture pour récupérer aussi les métadonnées).

### D. L'entraînement déjà effectué et ses résultats mesurés
Un premier entraînement complet de **5 époques** (avant le passage à 15 époques) a été exécuté sur CPU (`45 min 21 s`, sur `train=1996`, `val=249`) :
- Perte de validation descendue de `0.0513` (époque 1) à **`0.0078`** (époque 5).
- Évaluation sur **`test` (250 échantillons)** via `src/vision/evaluate.py` :
  - **Exactitude du style (`style_accuracy`)** : **`1.0000` (100 %)**
  - **Erreur moyenne (`MAE`) / quadratique (`RMSE`)** : `length` `4.39 / 5.18`, `crotch_depth` `0.84 / 1.07`, `low_wideness` `1.56 / 2.06`, `wideness` `0.034 / 0.042`, `wb_thickness` `0.078 / 0.097`.

### E. L'inférence (`src/vision/predict.py`)
- Remplace le squelette initial qui renvoyait de fausses valeurs fixes.
- Charge `checkpoints/dual_view_pants.pt`, passe les deux images dans le modèle, calcule la **confiance** (via `softmax`, qui transforme les scores en probabilités), dé-normalise les paramètres, masque les paramètres de ceinture si le style est sans ceinture, et classe la coupe (`short`, `bermuda`, `pantalon`).
- Peut aussi tourner en ligne de commande (`python -m src.vision.predict --front ... --back ...`) ou en mode secours (`allow_fallback=True`) pour tester l'interface même sans fichier `.pt`.

---

## 5. Comment fonctionne le moteur géométrique (`src/geometry/`)

### A. Courbes de patronage et distinction Short / Bermuda / Pantalon (`parametric.py`)
Au départ, toutes les pièces étaient des polygones droits à 6 sommets qui se ressemblaient tous. Nous avons remplacé cela par une vraie logique de patronage :
1. **Détection de la longueur réelle** : dans les données, `length` (~`-20` à `+45`) correspond à une hauteur de pièce d'environ `55 + length` cm (~35 cm pour un short, ~55–70 cm pour un bermuda, ~95–105 cm pour un pantalon long).
   - Le ratio `(55 + length) / 98` adapte donc directement la longueur du patron à partir de la mesure `outseam_cm` de l'utilisateur.
   - Pour un **short** (longueur d'entrejambe < 22 cm), on supprime la ligne et les crans du **genou**, et la largeur du bas suit le **tour de cuisse** (sinon le bas d'un short se resserrerait comme une cheville !).
2. **Prise en compte des 5 paramètres IA** : `wideness` élargit ou resserre le bassin/cuisse, `low_wideness` évase ou fusèle le bas, `crotch_depth` ajuste la hauteur de fourche, `wb_thickness` règle la hauteur de la ceinture (`2.6` à `7.6 cm`).
3. **Courbes de Bézier** : au lieu de traits droits, des courbes mathématiques lisses (quadratiques et cubiques) tracent le creux de taille devant, le rehaussement du dos, la **courbe de fourche en J** (plus profonde au dos qu'au devant), la courbe des hanches et l'entrejambe.
4. **Réparation automatique (`buffer(0)`)** : si deux points très proches créaient une minuscule boucle géométrique invalide, Shapely la répare proprement.
5. **Marge de couture (`personalize.py`)** : `apply_seam_allowance` ajoute la marge demandée tout autour de la pièce (`join_style="mitre"` pour garder des coins propres), ce qui crée deux contours distincts : la **ligne de couture** (intérieure) et la **ligne de coupe** (extérieure).
6. **Repères CAO (`PanelCAD`)** : chaque pièce reçoit son axe de **droit-fil** (sens du tissu), ses **crans d'assemblage** (petits traits rouges de repère au genou, à la fourche et au milieu de ceinture) et ses lignes horizontales (*Fourche*, *Genou*).

### B. Exports multi-formats (`exporter.py`)
- **`SVG`** : fichier vectoriel contenant les lignes de coupe (noir), les coutures en pointillés (vert), le droit-fil (bleu), les crans (rouge) et les noms des pièces.
- **`PDF`** : mise en page automatique à l'échelle sur une feuille A4 pour aperçu rapide ou impression de contrôle.
- **`DXF`** : format industriel pour logiciels de CAO textile (Lectra, Gerber, Clo3D, etc.), avec un calque séparé par pièce (`Lfront`, `Lback`, etc.) et un calque par ligne de couture (`Lfront_SEAM`, etc.).

---

## 6. Pipeline commun, API et Interface Streamlit

### A. Orchestration (`src/pipeline.py`)
Une fonction unique `reconstruct_pattern_pipeline` relie toute la chaîne :
`images → predict_from_images → build_parametric_pants_cad → export SVG / PDF / DXF → résumé des dimensions en cm et cm²`.
Cela garantit que l'API et Streamlit produisent exactement les mêmes résultats sans copier-coller de code.

### B. API Web (`src/api/main.py` & `schemas.py`)
- `GET /health` : vérifie que le serveur répond.
- `POST /reconstruct` : valide les 7 mensurations (+ aisance et marge) via **Pydantic** (refuse les valeurs négatives ou nulles), vérifie que les fichiers envoyés sont bien des images valides (sinon erreur HTTP `400`), exécute le pipeline et renvoie le style, les paramètres, les dimensions des pièces et les liens de téléchargement.
- `GET /exports/{job_id}/{fmt}` : permet de télécharger le fichier `svg`, `pdf` ou `dxf` généré (avec protection contre les chemins invalides).

### C. Interface utilisateur (`app/streamlit_app.py`)
- **Correctif d'import (`sys.path`)** : lorsqu'on lance `streamlit run app/streamlit_app.py`, Python ne cherche pas les modules à la racine du projet. Nous avons ajouté `PROJECT_ROOT` à `sys.path` pour éliminer l'erreur `ModuleNotFoundError: No module named 'src'`.
- **Améliorations visuelles et ergonomiques** :
  - Ajout d'une bannière éditoriale générée sur mesure (`app/assets/patternsewai_banner.png`).
  - Barre latérale dédiée aux mensurations, à l'aisance, à la marge de couture et au mode démo.
  - Cartes de synthèse (*Coupe détectée*, *Confiance modèle*, *Pièces générées*).
  - 3 onglets : **Plan de coupe 2D** (légende, couleurs Devant/Dos/Ceinture, coutures en pointillés, droit-fil, crans, cotes en cm), **Dimensions des pièces (cm)** et **Paramètres IA prédits**.
  - Boutons de téléchargement direct en **SVG**, **PDF** et **DXF**.

---

## 7. Qualité, tests et documentation

- **17 tests automatisés (`pytest -v`)** tous au vert :
  - `tests/test_data.py` : pas de fuite entre splits, vérification 80/20, rejet des images PNG corrompues.
  - `tests/test_vision.py` : dimensions des tenseurs, masquage des pantalons sans ceinture, perte insensible aux valeurs masquées, gestion d'erreurs, évaluation `MAE`/`RMSE`, inférence avec checkpoint synthétique et fallback, valeurs par défaut sans argument. (Inclus : correction d'une tolérance `1e-6` pour les arrondis `float32` sur échantillon unique).
  - `tests/test_geometry.py` : validité des polygones, lecture d'un `specification.json` réel, génération avec/sans ceinture, distinction visible selon les paramètres IA, distinction nette short vs pantalon long, exports `SVG`/`PDF`/`DXF` et calques DXF.
  - `tests/test_api.py` : `/health`, `/reconstruct` + téléchargements, rejet HTTP `400` d'une fausse image.
- **Documentation (`README.md`)** : guide complet pas-à-pas allant de l'installation de `uv` jusqu'à l'utilisation de la page Streamlit.

---

## 8. Ce que le projet sait faire vs ce qu'il ne sait pas encore faire

### Ce qu'il sait faire aujourd'hui
- Classer avec précision (`100 %` sur le test synthétique) un vêtement à plat (face + dos) entre **avec ceinture** et **sans ceinture**, et distinguer **short**, **bermuda** et **pantalon long**.
- Adapter les pièces du patron aux mensurations de l'utilisateur tout en conservant le style détecté sur la photo.
- Produire et exporter des patrons vectoriels propres (`SVG`, `PDF`, `DXF`) avec coutures, marges, droit-fil et crans.

### Ce qu'il ne sait pas encore faire (limites connues)
- **Prédire de façon fiable sur de vraies photos de téléphone à fond encombré** : le modèle a appris sur des images 3D à fond neutre ; pour le réel, il faudra ajouter un détourage automatique (ex. `rembg`) et ré-entraîner/fine-tuner sur quelques dizaines de vraies photos.
- **Deviner vos mensurations à partir d'une photo** : sans règle ni repère physique à côté du vêtement, une photo ne donne pas les centimètres réels.
- **Gérer les détails complexes de couture** : poches, braguette, pinces, passants, fermetures éclair ou coupes hors pantalons/shorts droits (jupes, vestes, pantalons à plis).
- **Imprimer un PDF découpé en plusieurs feuilles A4 à taille réelle** : le `PDF` actuel réduit tout le patron sur une seule page A4 pour visualisation (l'impression à l'échelle 1:1 passe par le `SVG` ou le `DXF`).
