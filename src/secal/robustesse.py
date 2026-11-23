"""Étape robustesse : variantes de la spécification principale (forêt aléatoire, origine glissante)."""
import json

import pandas as pd
from sklearn.metrics import average_precision_score

from secal.config import REPORTS, ensure_dirs, features, params
from secal.evaluate import jsonable
from secal.modeling import preparer, run
from secal.stats import boot, ci, summary


def mesure(df: pd.DataFrame, feats: list[str], target: str = "entree_suivant", theta: float | None = None) -> dict:
    r = run("rf", df, feats, target=target, theta=theta, schema="glissante")
    bx = boot(r["y"], {"rf": r["p"]}, r["groups"])
    sm = summary(r)
    return dict(n=sm["n"], e=sm["e"], ap=sm["ap"], ci=ci(bx["rf"]), freq=float(r["y"].mean()),
                ap_pers=float(average_precision_score(r["y"], r["rows"].part35.values)), det=sm["det"], alerts=sm["alerts"])


def main() -> None:
    ensure_dirs()
    P = params()
    F = features(P)
    p = preparer(P)
    niveaux = [f"prix_{c}_3m" for c in P["variables"]["cereales"]]
    pl = preparer(P)
    pl.loc[pl.annee == 2014, niveaux] = float("nan")
    variantes = {
        "2cycles": lambda: mesure(p, F, target="entree_2cycles"),
        "phasemax": lambda: mesure(preparer(P, regle="phasemax"), F),
        "stricte": lambda: mesure(preparer(P, regle="part20_stricte"), F),
        "sans2014": lambda: mesure(p[p.annee > P["donnees"]["premiere_annee"]].copy(), F),
        "niveaux": lambda: mesure(pl, F + niveaux),
        "prix2014": lambda: mesure(preparer(P, prix2014="conserve"), F),
        "sans_cycle": lambda: mesure(p, [f for f in F if f != "cycle_mars"]),
        "sans_etat": lambda: mesure(p, [f for f in F if f not in P["variables"]["etat"]]),
        "theta07": lambda: mesure(p, F, theta=0.7),
        "etat_crise": lambda: mesure(p, F, target="crise_suivant"),
    }
    out = {}
    for k, f in variantes.items():
        out[k] = f()
        print(f"{k:11s} PR-AUC {out[k]['ap']:.3f} [{out[k]['ci'][0]:.2f} ; {out[k]['ci'][1]:.2f}]", flush=True)
    json.dump(out, open(REPORTS / "robustesse.json", "w"), indent=1, default=jsonable)


if __name__ == "__main__":
    main()
