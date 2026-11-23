"""Tableau de bord (Streamlit) : décision, métriques, carte des risques, historique et interprétation.

Lancement : streamlit run app/dashboard.py
"""
import json

import pandas as pd
import streamlit as st

from secal.config import FIGURES, PROCESSED, REPORTS

st.set_page_config(page_title="secal-burkina", layout="wide")
st.title("Alerte précoce : entrées en crise alimentaire au Burkina Faso")

metr = json.load(open(REPORTS / "metrics.json"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Décision de déploiement", metr["decision"])
c2.metric("PR-AUC (forêt aléatoire)", f"{metr['pr_auc_rf']:.3f}")
c3.metric("PR-AUC (persistance)", f"{metr['pr_auc_persistance']:.3f}")
c4.metric("Entrées détectées (test)", f"{metr['entrees_detectees']} / 17")

st.subheader("Risque au prochain cycle (dernier cycle observé)")
prev = pd.read_csv(REPORTS / "prevision_prospective.csv")
col_a, col_b = st.columns([2, 3])
col_a.dataframe(prev[["province", "region", "proba", "alerte"]].rename(
    columns={"proba": "probabilité", "alerte": "alerte"}), hide_index=True, use_container_width=True)
col_b.image(str(FIGURES / "fig14_prospectif.png"), caption="Probabilité d'entrée en crise par province")

st.subheader("Historique d'une province")
panel = pd.read_csv(PROCESSED / "panel.csv")
prov = st.selectbox("Province", sorted(panel.province.unique()))
h = panel[panel.province == prov].sort_values("ordre")
h["cycle_lib"] = h.annee.astype(str) + " " + h.cycle
st.line_chart(h.set_index("cycle_lib")[["part_phase35"]].rename(columns={"part_phase35": "part en phase 3-5"}))

st.subheader("Interprétation")
t1, t2, t3 = st.tabs(["Valeurs SHAP", "Permutation par bloc", "Probabilités sur la période de test"])
t1.image(str(FIGURES / "fig10_shap.png"))
t2.image(str(FIGURES / "fig11_permutation.png"))
t3.image(str(FIGURES / "fig13_probabilites.png"))
st.caption("Outil d'aide à l'analyse, non substitut aux analyses du Cadre Harmonisé. Voir MODEL_CARD.md.")
