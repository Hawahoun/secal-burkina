# Journal des versions

## 1.4.0 — 2026-12-24

Version correspondant au mémoire après la seconde lecture du directeur de mémoire. Données inchangées ; la forêt aléatoire, la régression logistique et la persistance donnent les mêmes résultats qu'en 1.3.0.

- XGBoost : `scale_pos_weight` recalculé à chaque ajustement, y compris dans les plis internes (`XGBEquilibre`). PR-AUC 0,508 [0,36 ; 0,76] au lieu de 0,479.
- Horizon : la séparation temporelle exclut de l'apprentissage les observations dont la cible n'est pas encore connue à l'origine (`ordre + h ≤ origine`, h = 2 pour la cible à deux cycles). PR-AUC de la variante à deux cycles : 0,776 au lieu de 0,756.
- Importance par permutation : un même ordre de lignes est appliqué à toutes les variables d'un bloc (Figure 11).
- Nouvelle étape DVC `audit` (`reports/audit.json`) : appariement des marchés, sous-zones, effectifs des variables de prix, variations 2015, fenêtres incomplètes, périodes disponibles à chaque origine.
- `reports/resultats.json` : comparaison forêt/logit (provinces manquées, budgets d'alertes égaux, retrait d'une origine), classes de calibration, coefficients de Platt par origine, IC du gain de Brier, sensibilité de H3 au découpage de la zone et à la pondération par province, contrôle d'additivité de SHAP, XGBoost face à la projection du CH.
- Figure 9 : écarts XGBoost vs persistance et vs projection du CH ; Figure 10 : axe « contribution au score brut de la forêt ».
- API : signale les champs imputés, ne produit pas d'alerte d'entrée pour une province déjà en crise et refuse la prévision (HTTP 422) si la part en phase 3-5 du cycle courant manque.
- `docs/INVENTAIRE_DONNEES.md` (identifiants HDX, MD5, accès) et `reports/pytest.txt` (30 tests réussis).

## 1.3.0 — 2026-12-12

Version correspondant au mémoire après les observations du directeur de mémoire. Données, modèles et métriques inchangés.

- Figures 5 et 14 : cartes choroplèthes sur les limites des 45 provinces (GADM, `data/geo/`, versionné par DVC) ; étiquettes placées sans chevauchement.
- Figure 10 : barre de couleur des valeurs SHAP (bleu : valeur faible ; rouge : valeur élevée).
- Comparaison à la projection du CH à budget d'alertes égal (`T9.budget` dans `reports/resultats.json`) : avec 14 signaux, la forêt aléatoire détecte 8 des 11 entrées, comme la projection.
- API : la réponse de `/prevoir` distingue `score` et `seuil_score` (l'alerte compare le score brut au seuil) de `probabilite_recalibree`.
- Capture du tableau de bord à jour (`docs/tableau_de_bord.png`).

## 1.2.0 — 2026-11-26

Version correspondant au mémoire final, après les observations du rapporteur. Données, modèles et résultats inchangés par rapport à la 1.1.0.

- `docs/NOTATIONS.md` : notations et formules du chapitre 3 du mémoire, avec leur origine et la fonction du code qui les implémente.
- Test `test_cycles_manquants` : 45 provinces × 21 cycles = 945, les deux seuls province-cycles absents sont ceux de la Léraba en 2017 (943 observations).
- Fiche du modèle régénérée en version 1.2.0.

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
