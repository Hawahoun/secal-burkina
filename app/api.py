"""API REST du modèle déployé (FastAPI).

Lancement : uvicorn app.api:app --port 8000
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from secal import __version__
from secal.config import MODELS, REPORTS, features

app = FastAPI(title="secal-burkina", version=__version__,
              description="Risque d'entrée en crise alimentaire au cycle suivant, par province (Burkina Faso).")


class Variables(BaseModel):
    """Variables d'une province au cycle courant. Les valeurs absentes sont imputées par la médiane d'entraînement."""
    part35: float = Field(..., ge=0, le=1, description="Part de la population en phase 3-5 au cycle courant")
    part35_lag1: float | None = Field(None, ge=0, le=1)
    pluie_anomalie_jjas: float | None = Field(None, ge=0)
    pluie_anomalie_jj: float | None = Field(None, ge=0)
    ndvi_anomalie_as: float | None = Field(None, ge=0)
    var_prix_mil: float | None = None
    var_prix_sorgho: float | None = None
    var_prix_mais: float | None = None
    violence_evenements_3m: float | None = Field(None, ge=0)
    violence_victimes_3m: float | None = Field(None, ge=0)
    violence_evenements_12m: float | None = Field(None, ge=0)
    violence_victimes_12m: float | None = Field(None, ge=0)
    civils_evenements_3m: float | None = Field(None, ge=0)
    civils_victimes_3m: float | None = Field(None, ge=0)
    civils_evenements_12m: float | None = Field(None, ge=0)
    civils_victimes_12m: float | None = Field(None, ge=0)
    cycle_mars: int | None = Field(None, ge=0, le=1, description="1 pour le cycle de mars, 0 pour novembre")


@lru_cache(maxsize=1)
def modele() -> dict:
    return joblib.load(MODELS / "rf.joblib")


def prevoir(v: dict) -> dict:
    m = modele()
    x = np.array([[np.nan if v.get(f) is None else v[f] for f in m["features"]]], float)
    score = float(m["est"].predict_proba(x)[:, 1][0])
    proba = float(m["platt"].transform(np.array([score]))[0])
    # Le seuil d'alerte s'applique au score brut de la forêt aléatoire, pas à la probabilité recalibrée :
    # les deux grandeurs sont renvoyées sous des noms distincts pour éviter toute confusion.
    return {"score": round(score, 4), "seuil_score": round(m["tau"], 4), "alerte": bool(score >= m["tau"]),
            "probabilite_recalibree": round(proba, 4)}


@app.get("/sante")
def sante():
    try:
        metr = json.load(open(REPORTS / "metrics.json"))
    except FileNotFoundError:
        raise HTTPException(503, "Exécuter d'abord dvc repro (ou dvc pull).")
    return {"version": __version__, "variables": features(), "decision": metr["decision"],
            "pr_auc_rf": metr["pr_auc_rf"], "frequence_test": metr["frequence_test"]}


@app.post("/prevoir")
def route_prevoir(v: Variables):
    """Score brut, seuil d'alerte (sur le score), alerte, et probabilité recalibrée (Platt) à communiquer."""
    return prevoir(v.model_dump())


@app.get("/provinces")
def provinces():
    """Classement des provinces hors crise pour le dernier cycle observé."""
    df = pd.read_csv(REPORTS / "prevision_prospective.csv")
    return df.round(4).to_dict("records")
