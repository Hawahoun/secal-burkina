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
from secal.config import MODELS, REPORTS, features, params

app = FastAPI(title="secal-burkina", version=__version__,
              description="Risque d'entrée en crise alimentaire au cycle suivant, par province (Burkina Faso).")


class Variables(BaseModel):
    """Variables d'une province au cycle courant. Les valeurs absentes sont imputées par la médiane d'entraînement
    et listées dans la réponse (champ champs_imputes). La part courante en phase 3-5 est obligatoire : sans cycle
    courant du CH, la prévision est suspendue."""
    part35: float | None = Field(None, ge=0, le=1, description="Part de la population en phase 3-5 au cycle courant")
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


class HorsChamp(Exception):
    pass


def prevoir(v: dict) -> dict:
    """Prévision pour une province hors crise. Lève HorsChamp si le statut courant manque."""
    m = modele()
    if v.get("part35") is None:
        raise HorsChamp("Part courante en phase 3-5 absente : sans cycle courant du CH, la prévision est suspendue.")
    c = params()["cible"]
    imputes = [f for f in m["features"] if v.get(f) is None]
    if v["part35"] >= c["seuil_part35"] - c["tolerance"]:
        # Le modèle n'a été entraîné que sur des provinces hors crise : l'entrée en crise n'a pas de sens ici.
        return {"deja_en_crise": True, "score": None, "seuil_score": round(m["tau"], 4), "alerte": None,
                "probabilite_recalibree": None, "champs_imputes": imputes,
                "message": "Province déjà en crise au cycle courant (part ≥ 20 %) : hors du champ du modèle."}
    x = np.array([[np.nan if v.get(f) is None else v[f] for f in m["features"]]], float)
    score = float(m["est"].predict_proba(x)[:, 1][0])
    proba = float(m["platt"].transform(np.array([score]))[0])
    # Le seuil d'alerte s'applique au score brut de la forêt aléatoire, pas à la probabilité recalibrée :
    # les deux grandeurs sont renvoyées sous des noms distincts pour éviter toute confusion.
    return {"deja_en_crise": False, "score": round(score, 4), "seuil_score": round(m["tau"], 4),
            "alerte": bool(score >= m["tau"]), "probabilite_recalibree": round(proba, 4), "champs_imputes": imputes}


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
    """Score brut, seuil d'alerte (sur le score), alerte, probabilité recalibrée (Platt) et champs imputés.
    Province déjà en crise : deja_en_crise = true, sans score. Statut courant absent : erreur 422."""
    try:
        return prevoir(v.model_dump())
    except HorsChamp as e:
        raise HTTPException(422, str(e))


@app.get("/provinces")
def provinces():
    """Classement des provinces hors crise pour le dernier cycle observé."""
    df = pd.read_csv(REPORTS / "prevision_prospective.csv")
    return df.round(4).to_dict("records")
