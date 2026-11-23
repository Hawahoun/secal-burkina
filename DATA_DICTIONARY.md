# Dictionnaire des données

## Sources brutes (`data/raw`, versionnées par DVC)

| Dossier | Source | Contenu utilisé | Licence |
|---|---|---|---|
| `cadre_harmonise/` | CILSS / RPCA via HDX | Populations par phase, par zone, analyses courantes (mars, novembre) et projetées | CC BY |
| `prix_marches/` | PAM (WFP VAM) via HDX | Prix de détail au kg du mil, du sorgho et du maïs, par marché et par mois | CC BY-IGO |
| `pluviometrie/` | CHIRPS (UCSB / FEWS NET) via HDX | Pluie décadaire par province et sa moyenne de référence (`rfh`, `rfh_avg`) | CC BY |
| `ndvi/` | MODIS / WFP via HDX | NDVI décadaire par province et sa moyenne de référence (`vim`, `vim_avg`) | CC BY |
| `conflits_acled/` | ACLED via HDX (au 28 oct. 2026) | Événements et victimes par mois et par province : violence politique, ciblage des civils, manifestations | Conditions ACLED (usage non commercial, attribution) |
| `limites_admin/` | OCHA COD-AB | Codes et noms des régions et provinces | CC BY-IGO |

`inventaire.csv` donne pour chaque fichier l'URL HDX, la date de mise à jour et la licence.

## Panel (`data/processed/panel.csv`) : une ligne par province × cycle

Unité : 45 provinces × 2 cycles par an (mars, novembre), 2014-2024 ; 943 lignes (cycles non analysés absents).

| Variable | Définition |
|---|---|
| `annee`, `cycle` | Année et cycle d'analyse du CH (`mars` ou `novembre`) |
| `region`, `province` | Noms harmonisés (13 régions, 45 provinces) |
| `date_analyse` | 1er jour du mois d'analyse (t0) |
| `saison` | Campagne agricole de référence : année − 1 pour mars, année pour novembre |
| `phase` | Phase maximale des sous-zones de la province (1 à 5) |
| `pop_phase35`, `population` | Population en phase 3 à 5 et population analysée (somme des sous-zones) |
| `part_phase35` | `pop_phase35 / population` |
| `pluie_cumul_jjas` | Cumul de pluie juin-septembre de la saison (mm) |
| `pluie_anomalie_jjas`, `pluie_anomalie_jj` | Cumul juin-sept. (resp. juin-juil.) rapporté à la moyenne de référence (1 = normal) |
| `ndvi_anomalie_as` | NDVI moyen août-septembre rapporté à la moyenne de référence |
| `prix_<céréale>_3m` | Prix moyen (FCFA/kg) sur les 3 mois précédant t0 : moyenne des moyennes mensuelles des marchés de la province |
| `var_prix_<céréale>` | Variation sur 12 mois de ce prix (`prix / prix 12 mois avant − 1`) |
| `prix_<céréale>_impute` | 1 si la province n'a pas de marché suivi et reçoit la moyenne nationale |
| `violence_*`, `civils_*` | Événements et victimes ACLED sur les 3 et 12 mois précédant t0 |
| `manif_evenements_*` | Manifestations sur 3 et 12 mois (descriptif, non utilisé par le modèle) |
| `crise_part20` | 1 si `part_phase35 ≥ 0,20` (tolérance 1e-5 pour les arrondis) — **définition principale** |
| `crise_part20_stricte` | Même règle sans tolérance (robustesse) |
| `crise_phasemax` | 1 si `phase ≥ 3` (robustesse) |
| `crise` | Crise selon la règle choisie dans `params.yaml` (`cible.regle`) |
| `ordre` | Indice du cycle : (année − 2014) × 2 + (cycle = novembre) |
| `phase_lag1`, `part35_lag1`, `crise_lag1` | Valeurs au cycle précédent, seulement si celui-ci est consécutif |

## Table de modélisation (construite par `secal.modeling.preparer`)

| Variable | Définition |
|---|---|
| `crise_ref` | Statut de crise selon la règle retenue |
| `entree_suivant` | **Cible principale** : définie si la province est hors crise en t et que t+1 est observé ; vaut 1 si crise en t+1 |
| `entree_2cycles` | Entrée en crise en t+1 ou t+2 (robustesse) |
| `crise_suivant` | Crise en t+1, quel que soit l'état en t |
| `cycle_mars` | 1 pour le cycle de mars |

Les variables de marché de 2014 sont mises à manquant (pas de prix 12 mois avant pour la plupart des marchés) ; seules les **variations** de prix entrent dans le modèle, jamais les niveaux.

## Zone d'insécurité (`data/processed/zone_insecurite.csv`)

`zone = 1` pour les 22 provinces dont le nombre d'événements de violence politique ACLED 2018-2020 dépasse la médiane provinciale. Sert au test de l'hypothèse H3 (poids SHAP du bloc sécuritaire selon la zone).
