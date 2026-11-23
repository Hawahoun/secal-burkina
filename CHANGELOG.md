# Journal des versions

## 1.1.0 — 2026-11-23

Version correspondant au mémoire v1.1 (prise en compte des observations du rapporteur).

- Pipeline complet depuis les données brutes HDX, versionné par DVC (`ingest → build_panel → train → evaluate → robustesse → figures`) et entièrement paramétré par `params.yaml`.
- Règle de crise : part en phase 3-5 ≥ 20 % avec une tolérance de 1e-5 pour les arrondis du CH ; variantes « stricte » et « phase maximale ≥ 3 » en robustesse.
- Noms de régions harmonisés (« Boucle du Mouhoun »).
- Correction du cumul de pluie juin-septembre (`pluie_cumul_jjas`).
- Retards (`*_lag1`) calculés seulement lorsque le cycle précédent est consécutif.
- Validation à origine glissante (6 cycles de test), réglage des hyperparamètres par validation croisée interne groupée par province, seuil d'alerte de Sarlin (θ = 0,5), recalibrage de Platt, IC par bootstrap sur les provinces.
- Hypothèse H3 testée sur une zone d'insécurité définie par les données ACLED 2018-2020.
- Ajouts : API FastAPI, tableau de bord Streamlit, fiche modèle générée automatiquement, tests, intégration continue GitHub Actions, Docker.
