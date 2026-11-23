"""Étape train : modèles finaux réestimés sur toutes les observations (logit, forêt aléatoire, XGBoost)."""
import json

import joblib

from secal.config import MODELS, ensure_dirs, features, params
from secal.modeling import final_model, preparer


def main() -> None:
    ensure_dirs()
    p = params()
    df = preparer(p)
    feats = features(p)
    resume = {}
    for name in ["logit", "rf", "xgb"]:
        m = final_model(name, df, feats, p["cible"]["nom"])
        joblib.dump(m, MODELS / f"{name}.joblib")
        resume[name] = dict(params=m["params"], tau=m["tau"], n=m["n"], entrees=m["entrees"])
        print(name, resume[name])
    json.dump(resume, open(MODELS / "modeles.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
