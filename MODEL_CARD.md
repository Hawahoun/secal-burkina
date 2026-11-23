# Fiche du modèle : forêt aléatoire d'alerte précoce (secal-burkina)

*Générée par `dvc repro` (étape evaluate) – version 1.1.0, 2026-11-23.*

## Usage prévu
Classer les provinces du Burkina Faso selon leur risque d'**entrée en crise** (au moins 20 % de la population en
phase 3 ou plus du Cadre Harmonisé) au cycle suivant, pour orienter l'analyse des experts entre deux cycles.
Ce n'est pas un substitut aux analyses du Cadre Harmonisé.

## Données
Panel mars 2014 - mars 2024 : 807 observations hors crise, 34 entrées en crise.
Sources : Cadre Harmonisé (CILSS), CHIRPS, NDVI MODIS (PAM), prix du PAM, ACLED (plateforme HDX).

## Performances hors échantillon (validation temporelle à origine glissante, test 2021-2023)
Fréquence des entrées dans le test : 0.084.

| Modèle | PR-AUC [IC 95 %] | AUC | Rappel | Précision |
| --- | --- | --- | --- | --- |
| Régression logistique | 0.479 [0.33 ; 0.74] | 0.935 | 0.94 | 0.23 |
| Forêt aléatoire | 0.617 [0.41 ; 0.85] | 0.925 | 0.94 | 0.21 |
| XGBoost | 0.479 [0.33 ; 0.78] | 0.876 | 0.82 | 0.18 |
| Persistance (référence) | 0.364 [0.25 ; 0.57] | 0.912 | 1.00 | 0.09 |

## Modèle déployé
Forêt aléatoire, hyperparamètres {'m__max_depth': 5, 'm__max_features': 'sqrt', 'm__min_samples_leaf': 3}, seuil d'alerte τ = 0.2415, probabilités recalibrées (Platt).

## Décision de déploiement : **GO**
Critère fixé avant estimation : borne inférieure de l'IC à 95 % de la PR-AUC (0.41)
supérieure à la fréquence des entrées (0.084) et PR-AUC au moins égale à celle de la
persistance (0.364).

## Limites
- Peu d'événements (34) et aucune crise avant 2018 : incertitude élevée.
- La projection du CH porte sur juin-août, la cible sur octobre-décembre : comparaison défavorable à la projection.
- Données ACLED dépendantes de la couverture médiatique ; déplacements de population non mesurés.
- Découpage administratif antérieur à 2025 ; contributions SHAP prédictives, non causales.

## Mise à jour
À chaque nouveau cycle du CH : `dvc add data/raw`, `dvc repro`, `dvc metrics diff`.
