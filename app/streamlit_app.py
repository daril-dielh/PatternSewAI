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

from src.geometry.parametric import PanelCAD, layout_cad_panels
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
    """Dessine le plan de coupe CAO équilibré (jambes + ceintures centrées, légende hors zone)."""
    placements, total_w, total_h = layout_cad_panels(cad_panels)
    aspect = max(total_w / max(total_h, 1.0), 1.2)
    fig_w = 13.0
    fig_h = max(min(fig_w / aspect + 1.4, 8.6), 5.2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#f8fafc")
    ax.set_facecolor("#ffffff")

    for placed in placements:
        panel = cad_panels[placed.name]
        cut = panel.cut_polygon
        seam = panel.seam_polygon
        if cut.is_empty:
            continue
        stroke, fill = ROLE_COLORS.get(panel.role, ("#1f2937", "#e5e7eb"))
        shift_x = placed.shift_x
        shift_y = placed.shift_y
        minx, miny, maxx, maxy = cut.bounds

        # 1. Ligne de coupe extérieure (trait plein) + remplissage contrasté.
        cut_xs = [x + shift_x for x, _ in cut.exterior.coords]
        cut_ys = [y + shift_y for _, y in cut.exterior.coords]
        ax.fill(cut_xs, cut_ys, color=fill, alpha=0.65, zorder=2)
        ax.plot(cut_xs, cut_ys, color=stroke, linewidth=2.0, zorder=3)

        # 2. Ligne de couture intérieure (pointillés).
        seam_xs = [x + shift_x for x, _ in seam.exterior.coords]
        seam_ys = [y + shift_y for _, y in seam.exterior.coords]
        ax.plot(
            seam_xs,
            seam_ys,
            color=stroke,
            linewidth=1.05,
            linestyle="--",
            alpha=0.9,
            zorder=4,
        )

        # 3. Lignes de repère (fourche / genou) avec étiquette décalée au centre du trait.
        for label, p_a, p_b in panel.reference_lines:
            ax.plot(
                [p_a[0] + shift_x, p_b[0] + shift_x],
                [p_a[1] + shift_y, p_b[1] + shift_y],
                color="#64748b",
                linewidth=0.85,
                linestyle=":",
                zorder=4,
            )
            mid_ref_x = (p_a[0] + p_b[0]) / 2.0 + shift_x
            ax.text(
                mid_ref_x,
                p_a[1] + shift_y + 1.0,
                label,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#475569",
                bbox={"boxstyle": "round,pad=0.12", "fc": "#ffffff", "ec": "none", "alpha": 0.75},
                zorder=5,
            )

        # 4. Flèche de droit-fil.
        g0, g1 = panel.grainline
        ax.annotate(
            "",
            xy=(g1[0] + shift_x, g1[1] + shift_y),
            xytext=(g0[0] + shift_x, g0[1] + shift_y),
            arrowprops={"arrowstyle": "<->", "color": "#2563eb", "lw": 1.25},
            zorder=4,
        )

        # 5. Crans d'assemblage.
        for n0, n1 in panel.notches:
            ax.plot(
                [n0[0] + shift_x, n1[0] + shift_x],
                [n0[1] + shift_y, n1[1] + shift_y],
                color="#dc2626",
                linewidth=1.8,
                solid_capstyle="butt",
                zorder=6,
            )

        cx = shift_x + (minx + maxx) / 2.0
        if panel.role == "waistband":
            # Étiquette placée au-dessus de la ceinture pour ne jamais masquer la pièce.
            ax.text(
                cx,
                shift_y + maxy + 2.2,
                f"{panel.name}  ({placed.width_cm:.1f} × {placed.height_cm:.1f} cm)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#78350f",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "fc": "#fffbeb",
                    "ec": stroke,
                    "lw": 0.9,
                    "alpha": 0.95,
                },
                zorder=7,
            )
        else:
            # Place l'étiquette dans la plus grande zone verticale libre entre repères (sans masquer Fourche/Genou).
            y_low = shift_y + miny + 1.5
            y_high = shift_y + maxy - 3.0
            ref_ys = sorted(
                p_a[1] + shift_y
                for _, p_a, _ in panel.reference_lines
                if y_low < p_a[1] + shift_y < y_high
            )
            bands = list(zip([y_low, *ref_ys], [*ref_ys, y_high], strict=True))
            best_low, best_high = max(bands, key=lambda b: b[1] - b[0])
            cy = (best_low + best_high) / 2.0
            label_x = g0[0] + shift_x
            ax.text(
                label_x,
                cy,
                f"{panel.name}\n{placed.width_cm:.1f} × {placed.height_cm:.1f} cm",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "fc": "#ffffff",
                    "ec": stroke,
                    "lw": 0.9,
                    "alpha": 0.94,
                },
                zorder=7,
            )

    # Échelle graphique de référence (20 cm) en bas à gauche.
    pad_x = 8.0
    pad_bottom = 11.0
    pad_top = 8.0
    scale_len = 20.0
    if total_w >= 40.0:
        sx0, sx1, sy = 0.0, scale_len, -6.0
        ax.plot([sx0, sx1], [sy, sy], color="#0f172a", linewidth=2.0, zorder=6)
        ax.plot([sx0, sx0], [sy - 1.2, sy + 1.2], color="#0f172a", linewidth=1.6, zorder=6)
        ax.plot([sx1, sx1], [sy - 1.2, sy + 1.2], color="#0f172a", linewidth=1.6, zorder=6)
        ax.text(
            (sx0 + sx1) / 2.0,
            sy - 1.8,
            f"{scale_len:.0f} cm",
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_xlim(-pad_x, total_w + pad_x)
    ax.set_ylim(-pad_bottom, total_h + pad_top)
    ax.set_aspect("equal", adjustable="box")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")

    legend_items = [
        Line2D([0], [0], color="#1e3a8a", lw=2.2, label="Devant (coupe)"),
        Line2D([0], [0], color="#0f766e", lw=2.2, label="Dos (coupe)"),
        Line2D([0], [0], color="#b45309", lw=2.2, label="Ceinture"),
        Line2D([0], [0], color="#334155", lw=1.2, ls="--", label="Ligne de couture"),
        Line2D([0], [0], color="#2563eb", lw=1.3, label="Droit-fil"),
        Line2D([0], [0], color="#dc2626", lw=1.8, label="Crans d'assemblage"),
    ]
    ax.set_xlabel("Largeur (cm)", fontsize=9, color="#334155")
    ax.set_ylabel("Hauteur (cm)", fontsize=9, color="#334155")
    ax.set_title(
        "Plan de coupe CAO — Patron personnalisé (échelle réelle en cm)",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        pad=30,
    )
    ax.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=8.2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        ncol=6,
    )
    ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.55, zorder=1)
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
