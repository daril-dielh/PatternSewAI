"""Interface utilisateur Streamlit pour le prototype pantalon PatternSewAI."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.lines import Line2D
from PIL import UnidentifiedImageError

# `streamlit run app/streamlit_app.py` ajoute `app/` à sys.path mais pas la racine du dépôt.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry.parametric import PanelCAD
from src.geometry.personalize import BodyMeasurements
from src.pipeline import reconstruct_pattern_pipeline
from src.vision.evaluate import DEFAULT_CHECKPOINT

BANNER_PATH = PROJECT_ROOT / "app" / "assets" / "patternsewai_banner.png"

ROLE_COLORS: dict[str, tuple[str, str]] = {
    "front": ("#1e3a8a", "#dbeafe"),
    "back": ("#0f766e", "#ccfbf1"),
    "waistband": ("#b45309", "#fef3c7"),
}

st.set_page_config(page_title="PatternSewAI — Pantalons", layout="wide")


def _plot_cad_pattern(cad_panels: dict[str, PanelCAD]) -> plt.Figure:
    """Dessine le plan de coupe CAO complet (coupe, couture, droit-fil, crans, cotes)."""
    fig, ax = plt.subplots(figsize=(13, 6.2), facecolor="#fafafa")
    ax.set_facecolor("#ffffff")

    offset_x = 0.0
    for name, panel in cad_panels.items():
        cut = panel.cut_polygon
        seam = panel.seam_polygon
        if cut.is_empty:
            continue
        stroke, fill = ROLE_COLORS.get(panel.role, ("#1f2937", "#e5e7eb"))
        minx, miny, maxx, maxy = cut.bounds
        shift_x = offset_x - minx
        shift_y = -miny

        # 1. Ligne de coupe extérieure (trait plein) + remplissage léger.
        cut_xs = [x + shift_x for x, _ in cut.exterior.coords]
        cut_ys = [y + shift_y for _, y in cut.exterior.coords]
        ax.fill(cut_xs, cut_ys, color=fill, alpha=0.55)
        ax.plot(cut_xs, cut_ys, color=stroke, linewidth=1.9)

        # 2. Ligne de couture intérieure (pointillés).
        seam_xs = [x + shift_x for x, _ in seam.exterior.coords]
        seam_ys = [y + shift_y for _, y in seam.exterior.coords]
        ax.plot(seam_xs, seam_ys, color=stroke, linewidth=1.1, linestyle="--", alpha=0.9)

        # 3. Lignes de repère (fourche / genou).
        for label, p_a, p_b in panel.reference_lines:
            ax.plot(
                [p_a[0] + shift_x, p_b[0] + shift_x],
                [p_a[1] + shift_y, p_b[1] + shift_y],
                color="#6b7280",
                linewidth=0.75,
                linestyle=":",
            )
            ax.text(
                p_a[0] + shift_x + 1.0,
                p_a[1] + shift_y + 0.8,
                label,
                fontsize=7,
                color="#4b5563",
            )

        # 4. Flèche de droit-fil.
        g0, g1 = panel.grainline
        ax.annotate(
            "",
            xy=(g1[0] + shift_x, g1[1] + shift_y),
            xytext=(g0[0] + shift_x, g0[1] + shift_y),
            arrowprops={"arrowstyle": "<->", "color": "#2563eb", "lw": 1.1},
        )

        # 5. Crans d'assemblage.
        for n0, n1 in panel.notches:
            ax.plot(
                [n0[0] + shift_x, n1[0] + shift_x],
                [n0[1] + shift_y, n1[1] + shift_y],
                color="#dc2626",
                linewidth=1.5,
            )

        width_cm = maxx - minx
        height_cm = maxy - miny
        cx = shift_x + (minx + maxx) / 2.0
        cy = shift_y + (miny + maxy) / 2.0
        ax.text(
            cx,
            cy,
            f"{name}\n{width_cm:.1f} × {height_cm:.1f} cm",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": stroke, "alpha": 0.85},
        )
        offset_x += width_cm + 10.0

    legend_items = [
        Line2D([0], [0], color="#1e3a8a", lw=2, label="Devant (coupe)"),
        Line2D([0], [0], color="#0f766e", lw=2, label="Dos (coupe)"),
        Line2D([0], [0], color="#b45309", lw=2, label="Ceinture (si présente)"),
        Line2D([0], [0], color="#374151", lw=1.2, ls="--", label="Ligne de couture"),
        Line2D([0], [0], color="#2563eb", lw=1.2, label="Droit-fil"),
        Line2D([0], [0], color="#dc2626", lw=1.5, label="Crans d'assemblage"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=8, frameon=True, ncol=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Largeur (cm)")
    ax.set_ylabel("Hauteur (cm)")
    ax.set_title("Plan de coupe CAO — Patron personnalisé (échelle réelle en cm)")
    ax.grid(True, linestyle="--", alpha=0.28)
    fig.tight_layout()
    return fig


st.title("PatternSewAI — Reconstruction de patrons de pantalons")
st.caption("Prototype hybride : analyse bi-vue (face & dos) + patronage paramétrique 2D en cm")

if BANNER_PATH.is_file():
    st.image(str(BANNER_PATH), use_container_width=True)

with st.sidebar:
    st.header("Mensurations corporelles (cm)")
    waist = st.number_input("Tour de taille", min_value=40.0, max_value=160.0, value=76.0)
    hip = st.number_input("Tour de bassin", min_value=60.0, max_value=180.0, value=98.0)
    thigh = st.number_input("Tour de cuisse", min_value=30.0, max_value=100.0, value=58.0)
    hem = st.number_input("Tour de bas", min_value=20.0, max_value=90.0, value=40.0)
    outseam = st.number_input(
        "Longueur latérale jambe entière",
        min_value=60.0,
        max_value=140.0,
        value=102.0,
        help="Longueur totale de référence (adaptée automatiquement si l'IA détecte un short ou bermuda).",
    )
    inseam = st.number_input("Entrejambe", min_value=45.0, max_value=110.0, value=76.0)
    crotch = st.number_input("Hauteur de fourche", min_value=15.0, max_value=45.0, value=26.0)

    st.divider()
    st.subheader("Options de patronage")
    ease_cm = st.number_input("Aisance (cm)", min_value=0.0, max_value=20.0, value=2.0)
    seam_allowance_cm = st.number_input(
        "Marge de couture (cm)", min_value=0.0, max_value=5.0, value=1.0
    )
    has_checkpoint = DEFAULT_CHECKPOINT.is_file()
    allow_fallback = st.checkbox(
        "Mode démo si checkpoint absent",
        value=not has_checkpoint,
        help="Utilise une prédiction par défaut si checkpoints/dual_view_pants.pt n'existe pas.",
    )

col1, col2 = st.columns(2)
with col1:
    front_file = st.file_uploader("Photo vue de face", type=["png", "jpg", "jpeg"])
    if front_file is not None:
        st.image(front_file, caption="Vue de face", width=280)
with col2:
    back_file = st.file_uploader("Photo vue de dos", type=["png", "jpg", "jpeg"])
    if back_file is not None:
        st.image(back_file, caption="Vue de dos", width=280)

if st.button("Générer le patron", type="primary", use_container_width=True):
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
                with st.spinner("Analyse des photos et génération du patron 2D..."):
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
                cut_label = pred.get("cut_category", "pantalon").capitalize()
                belt_label = (
                    "avec ceinture" if pred["style"] == "wb_pants_straight" else "sans ceinture"
                )
                k1, k2, k3 = st.columns(3)
                k1.metric("Coupe détectée", f"{cut_label} ({belt_label})")
                k2.metric("Confiance modèle", f"{pred['confidence']:.1%}")
                k3.metric("Pièces générées", f"{len(result['panels'])}")

                tab_cad, tab_dims, tab_ai = st.tabs(
                    ["Plan de coupe 2D", "Dimensions des pièces (cm)", "Paramètres IA prédits"]
                )
                with tab_cad:
                    fig = _plot_cad_pattern(result["cad_panels"])
                    st.pyplot(fig)
                    plt.close(fig)
                with tab_dims:
                    st.dataframe(result["panels"], use_container_width=True)
                with tab_ai:
                    st.json({"mode": pred["mode"], "parametres_predits": pred["parameters"]})

                exports = result["exports"]
                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    "Télécharger SVG",
                    data=exports["svg"].read_bytes(),
                    file_name="patron_pantalon.svg",
                    mime="image/svg+xml",
                    use_container_width=True,
                )
                d2.download_button(
                    "Télécharger PDF",
                    data=exports["pdf"].read_bytes(),
                    file_name="patron_pantalon.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
                d3.download_button(
                    "Télécharger DXF",
                    data=exports["dxf"].read_bytes(),
                    file_name="patron_pantalon.dxf",
                    mime="application/dxf",
                    use_container_width=True,
                )
