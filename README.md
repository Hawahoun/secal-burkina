# secal-burkina

Prévision précoce des **entrées en crise alimentaire** (part de la population en phase 3-5 du Cadre Harmonisé ≥ 20 %) au cycle suivant, pour les 45 provinces du Burkina Faso, à partir de données climatiques, de marché et sécuritaires (2014-2024).

Code source du mémoire de Master *Fouille de Données et Intelligence Artificielle* (UV-BF) de H. Pauline BICABA, **version 1.4**.

## Résultats de référence (v1.4)

| | Valeur |
|---|---|
| Échantillon principal | 807 observations province × cycle, 34 entrées en crise |
| Test (6 cycles, mars 2021 → nov. 2023, origine glissante) | 203 obs., 17 entrées (fréquence 0,084) |
| PR-AUC forêt aléatoire | **0,617** [IC 95 % : 0,41 ; 0,85] |
| PR-AUC logit / XGBoost | 0,479 / 0,508 |
| PR-AUC persistance (référence naïve) | 0,364 |
| Modèle déployé | Forêt aléatoire (max_depth 5, max_features sqrt, min_samples_leaf 3), seuil τ = 0,2415 |
| Décision | GO |

`dvc metrics show` affiche les valeurs du dernier `dvc repro` ; `dvc metrics diff` les compare entre versions.

## Organisation

```
params.yaml              tous les paramètres (règle de crise, variables, validation, grilles)
dvc.yaml / dvc.lock      pipeline : ingest → build_panel → audit → train → evaluate → robustesse → figures
data/raw.dvc             données brutes versionnées par DVC (HDX : CH, WFP, CHIRPS, NDVI, ACLED)
src/secal/
  config.py              chemins et lecture des paramètres
  ingest.py              lecture et normalisation des fichiers bruts → data/interim
  build_panel.py         panel province × cycle → data/processed/panel.csv
  modeling.py            cibles, prétraitement, grilles, validation, seuil de Sarlin, recalibrage de Platt
  audit.py               contrôles des données (marchés, sous-zones, effectifs, fenêtres) → reports/audit.json
  stats.py               bootstrap par province
  train.py               modèles finaux → models/
  evaluate.py            tableaux et hypothèses du mémoire → reports/, MODEL_CARD.md
  robustesse.py          10 variantes → reports/robustesse.json
  figures.py             figures du mémoire → reports/figures/
app/api.py               API REST (FastAPI)
app/dashboard.py         tableau de bord (Streamlit)
docs/NOTATIONS.md        notations et formules du mémoire, reliées au code
docs/INVENTAIRE_DONNEES.md  inventaire des fichiers bruts (identifiants HDX, MD5) et modalités d’accès
reports/pytest.txt       rapport de la suite de tests (30 réussis)
data/geo/                limites des provinces (GADM) pour les cartes, versionnées par DVC
tests/                   intégrité du panel, absence de fuite, fonctions, API
```

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
dvc pull            # données brutes (et sorties en cache) depuis le remote DVC
dvc repro           # exécute uniquement les étapes dont les entrées ont changé (≈ 1 h la première fois)
dvc metrics show
pytest -q
```

Sans accès au remote DVC : placer les fichiers listés dans `data/raw/inventaire.csv` (téléchargeables sur HDX) dans `data/raw/`, puis `dvc add data/raw` et `dvc repro`.

## Mettre à jour avec un nouveau cycle du Cadre Harmonisé

1. Remplacer les fichiers concernés dans `data/raw/`.
2. `dvc add data/raw && git add data/raw.dvc`
3. Si nécessaire, prolonger `validation.fin_test` dans `params.yaml`.
4. `dvc repro && dvc metrics diff`
5. `git commit -m "Données <mois année>" && git tag donnees-<aaaa-mm> && dvc push && git push --tags`

## Utiliser le modèle

![Tableau de bord](docs/tableau_de_bord.png)

```bash
uvicorn app.api:app --port 8000          # http://localhost:8000/docs
streamlit run app/dashboard.py           # http://localhost:8501
# ou, après dvc repro / dvc pull :
docker compose up --build
```

```bash
curl -X POST localhost:8000/prevoir -H "Content-Type: application/json" \
     -d '{"part35": 0.12, "part35_lag1": 0.08, "violence_evenements_12m": 40, "cycle_mars": 0}'
# {"score": ..., "seuil_score": 0.2415, "alerte": ..., "probabilite_recalibree": ...}
# L'alerte compare le score brut au seuil_score ; la probabilité recalibrée est l'estimation à communiquer.
```

Les variables non fournies sont imputées par la médiane d'entraînement. Le modèle est un outil d'aide à l'analyse et ne remplace pas les analyses du Cadre Harmonisé (voir `MODEL_CARD.md`).

## Étiquettes Git

| Étiquette | Contenu |
|---|---|
| `donnees-2026-10` | instantané des données brutes (ACLED au 28 oct. 2026) |
| `v1.1` | code et résultats révisés après relecture du protocole |
| `v1.2` | notations documentées, résultats identiques à la v1.1 |
| `v1.3` | version finale du mémoire (observations du directeur : cartes, SHAP, budget d'alertes, API) |
| `v1.4` | corrections après les observations du directeur (poids XGBoost, permutation par bloc, horizon à deux cycles, audits, API) |
| `modele-v1.1` | modèle déployé (models/rf.joblib dans le cache DVC) |

`git checkout v1.4 && dvc checkout` restaure exactement le code, les données et les modèles de cette version.

## Licence

Code sous licence MIT. Les données restent soumises aux licences de leurs producteurs (voir `DATA_DICTIONARY.md`). Pour citer : `CITATION.cff`.
