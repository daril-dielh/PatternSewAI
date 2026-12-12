"""Interface utilisateur Streamlit pour le prototype pantalon PatternSewAI."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PatternSewAI — Pantalons", layout="wide")
st.title("PatternSewAI — Reconstruction de patrons de pantalons")
st.caption("Prototype v1 : deux vues à plat (face et dos) + mensurations utilisateur")

col1, col2 = st.columns(2)
with col1:
    front_file = st.file_uploader("Photo vue de face", type=["png", "jpg", "jpeg"])
with col2:
    back_file = st.file_uploader("Photo vue de dos", type=["png", "jpg", "jpeg"])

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

if st.button("Générer le patron", type="primary"):
    if front_file is None or back_file is None:
        st.warning("Veuillez importer les deux vues (face et dos) avant de lancer.")
    else:
        # État prototype : confirme la réception des 2 vues et des mensurations avant
        # le branchement complet vers l'API FastAPI (/reconstruct) et les exports SVG/PDF/DXF.
        st.success(
            f"Entrées prêtes (taille={waist} cm, bassin={hip} cm, longueur={outseam} cm). "
            "Connectez l'appel vers src/api ou src/vision + src/geometry."
        )
