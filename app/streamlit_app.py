"""Interface utilisateur Streamlit pour le prototype pantalon PatternSewAI."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from PIL import UnidentifiedImageError
from shapely.geometry import Polygon

# `streamlit run app/streamlit_app.py` ajoute `app/` à sys.path mais pas la racine du dépôt.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry.personalize import BodyMeasurements
from src.pipeline import reconstruct_pattern_pipeline
from src.vision.evaluate import DEFAULT_CHECKPOINT

st.set_page_config(page_title="PatternSewAI — Pantalons", layout="wide")
st.title("PatternSewAI — Reconstruction de patrons de pantalons")
st.caption("Prototype v1 : deux vues à plat (face et dos) + mensurations utilisateur")


def _plot_pattern_polygons(polygons: dict[str, Polygon]) -> plt.Figure:
    """Dessine les pièces du patron côte à côte en centimètres pour l'aperçu Streamlit."""
    fig, ax = plt.subplots(figsize=(11, 5))
    offset_x = 0.0
    for name, poly in polygons.items():
        if poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        xs = [x - minx + offset_x for x, _ in poly.exterior.coords]
        ys = [y - miny for _, y in poly.exterior.coords]
        ax.plot(xs, ys, linewidth=1.8, color="#1f2937")
        ax.fill(xs, ys, alpha=0.12)
        ax.text(
            offset_x + (maxx - minx) / 2,
            (maxy - miny) / 2,
            name,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        offset_x += (maxx - minx) + 12.0

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Largeur (cm)")
    ax.set_ylabel("Hauteur (cm)")
    ax.set_title("Aperçu des pièces reconstruites (marge de couture incluse)")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


col1, col2 = st.columns(2)
with col1:
    front_file = st.file_uploader("Photo vue de face", type=["png", "jpg", "jpeg"])
    if front_file is not None:
        st.image(front_file, caption="Vue de face", width=260)
with col2:
    back_file = st.file_uploader("Photo vue de dos", type=["png", "jpg", "jpeg"])
    if back_file is not None:
        st.image(back_file, caption="Vue de dos", width=260)

st.subheader("Mensurations corporelles (cm)")
m1, m2, m3, m4 = st.columns(4)
waist = m1.number_input("Tour de taille", min_value=40.0, max_value=160.0, value=76.0)
hip = m2.number_input("Tour de bassin", min_value=60.0, max_value=180.0, value=98.0)
thigh = m3.number_input("Tour de cuisse", min_value=30.0, max_value=100.0, value=58.0)
hem = m4.number_input("Tour de bas", min_value=20.0, max_value=90.0, value=40.0)

m5, m6, m7 = st.columns(3)
outseam = m5.number_input("Longueur latérale", min_value=60.0, max_value=140.0, value=102.0)
inseam = m6.number_input("Entrejambe", min_value=45.0, max_value=110.0, value=76.0)
crotch = m7.number_input("Hauteur de fourche", min_value=15.0, max_value=45.0, value=26.0)

c1, c2, c3 = st.columns(3)
ease_cm = c1.number_input("Aisance (cm)", min_value=0.0, max_value=20.0, value=2.0)
seam_allowance_cm = c2.number_input(
    "Marge de couture (cm)", min_value=0.0, max_value=5.0, value=1.0
)
has_checkpoint = DEFAULT_CHECKPOINT.is_file()
allow_fallback = c3.checkbox(
    "Mode démo si checkpoint absent",
    value=not has_checkpoint,
    help="Utilise une prédiction par défaut si checkpoints/dual_view_pants.pt n'existe pas.",
)

if st.button("Générer le patron", type="primary"):
    if front_file is None or back_file is None:
        st.warning("Veuillez importer les deux vues (face et dos) avant de lancer.")
    else:
        measurements = BodyMeasurements(
            waist_cm=waist,
            hip_cm=hip,
            thigh_cm=thigh,
            hem_cm=hem,
            outseam_cm=outseam,
            inseam_cm=inseam,
            crotch_depth_cm=crotch,
            ease_cm=ease_cm,
            seam_allowance_cm=seam_allowance_cm,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            work_dir = Path(tmp_dir)
            front_path = work_dir / "front.png"
            back_path = work_dir / "back.png"
            front_path.write_bytes(front_file.getvalue())
            back_path.write_bytes(back_file.getvalue())

            try:
                result = reconstruct_pattern_pipeline(
                    front_path=front_path,
                    back_path=back_path,
                    measurements=measurements,
                    output_dir=work_dir / "exports",
                    allow_fallback=allow_fallback,
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Impossible de lire les images importées : {exc}")
            else:
                pred = result["prediction"]
                st.success(
                    f"Style prédit : **{pred['style']}** "
                    f"(confiance : {pred['confidence']:.1%}, mode : `{pred['mode']}`)"
                )
                st.json({"parametres_predits": pred["parameters"], "pieces_cm": result["panels"]})

                fig = _plot_pattern_polygons(result["polygons"])
                st.pyplot(fig)
                plt.close(fig)

                exports = result["exports"]
                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    "Télécharger SVG",
                    data=exports["svg"].read_bytes(),
                    file_name="patron_pantalon.svg",
                    mime="image/svg+xml",
                )
                d2.download_button(
                    "Télécharger PDF",
                    data=exports["pdf"].read_bytes(),
                    file_name="patron_pantalon.pdf",
                    mime="application/pdf",
                )
                d3.download_button(
                    "Télécharger DXF",
                    data=exports["dxf"].read_bytes(),
                    file_name="patron_pantalon.dxf",
                    mime="application/dxf",
                )
