"""Préparation des données de modélisation, modèles, validation imbriquée, seuil de Sarlin et recalibrage de Platt."""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, ParameterGrid, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from secal.config import PROCESSED, params

warnings.filterwarnings("ignore")

REGLES = {"part20": "crise_part20", "part20_stricte": "crise_part20_stricte", "phasemax": "crise_phasemax"}
# Nombre de cycles entre l'origine et le dernier statut utilisé par chaque cible.
HORIZON = {"entree_suivant": 1, "crise_suivant": 1, "entree_2cycles": 2}


def horizon(target: str) -> int:
    return HORIZON[target]


def preparer(p: dict | None = None, panel: pd.DataFrame | None = None, regle: str | None = None,
             prix2014: str | None = None) -> pd.DataFrame:
    """Table de modélisation : variables, statut de crise et cibles au cycle suivant."""
    p = p or params()
    df = (panel if panel is not None else pd.read_csv(PROCESSED / "panel.csv")).copy()
    df["ordre"] = (df.annee - p["donnees"]["premiere_annee"]) * 2 + (df.cycle == "novembre").astype(int)
    df["part35"] = df.part_phase35
    df["cycle_mars"] = (df.cycle == "mars").astype(int)
    if (prix2014 or p["variables"]["prix_2014"]) == "manquant":
        df.loc[df.annee == 2014, p["variables"]["marches"]] = np.nan
    df["crise_ref"] = df[REGLES[regle or p["cible"]["regle"]]]
    df = df.sort_values(["province", "ordre"]).reset_index(drop=True)
    g = df.groupby("province")
    suiv1 = g.ordre.shift(-1) == df.ordre + 1
    suiv2 = g.ordre.shift(-2) == df.ordre + 2
    prec = g.ordre.shift(1) == df.ordre - 1
    c1, c2 = g.crise_ref.shift(-1), g.crise_ref.shift(-2)
    df["crise_suivant"] = np.where(suiv1, c1, np.nan)
    df["entree_suivant"] = np.where((df.crise_ref == 0) & suiv1, c1, np.nan)
    df["entree_2cycles"] = np.where((df.crise_ref == 0) & suiv1 & suiv2, np.maximum(c1, c2), np.nan)
    df["part35_lag1"] = np.where(prec, g.part35.shift(1), np.nan)
    return df


class Winsor(BaseEstimator, TransformerMixin):
    """Écrêtage aux quantiles 1 % et 99 %, estimés sur l'entraînement."""

    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X, 1, axis=0)
        self.hi_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


class XGBEquilibre(XGBClassifier):
    """XGBoost dont le poids des positifs (scale_pos_weight = n0/n1) est recalculé à chaque ajustement,
    sur l'échantillon effectivement reçu : entraînement externe comme plis internes de la validation."""

    def fit(self, X, y, **kw):
        y = np.asarray(y)
        self.set_params(scale_pos_weight=float((y == 0).sum() / max((y == 1).sum(), 1)))
        return super().fit(X, y, **kw)


def make(name: str, seed: int | None = None) -> Pipeline:
    seed = params()["seed"] if seed is None else seed
    pre = [("w", Winsor()), ("imp", SimpleImputer(strategy="median"))]
    if name == "logit":
        return Pipeline(pre + [("sc", StandardScaler()),
                               ("m", LogisticRegression(class_weight="balanced", max_iter=2000))])
    if name == "rf":
        n = params()["modeles"]["rf"]["n_estimators"]
        return Pipeline(pre + [("m", RandomForestClassifier(n_estimators=n, class_weight="balanced_subsample",
                                                            random_state=seed, n_jobs=2))])
    if name == "xgb":
        return Pipeline(pre + [("m", XGBEquilibre(eval_metric="logloss", random_state=seed, n_jobs=2, verbosity=0))])
    raise ValueError(name)


def grille(name: str) -> dict:
    g = dict(params()["modeles"][name])
    g.pop("n_estimators", None) if name == "rf" else None
    return {f"m__{k}": (v if isinstance(v, list) else [v]) for k, v in g.items()}


def inner_cv() -> GroupKFold:
    return GroupKFold(n_splits=params()["validation"]["plis_internes"])


def fit_tuned(name: str, X, y, g):
    """Optimisation des hyperparamètres par validation interne groupée par province (critère : PR-AUC)."""
    best, bs = None, -1
    for prm in ParameterGrid(grille(name)):
        est = make(name).set_params(**prm)
        pr = cross_val_predict(est, X, y, groups=g, cv=inner_cv(), method="predict_proba")[:, 1]
        s = average_precision_score(y, pr)
        if s > bs:
            bs, best = s, prm
    return make(name).set_params(**best).fit(X, y), best


def best_tau(y, p, theta: float = 0.5) -> float:
    """Seuil minimisant la perte de Sarlin : θ·FN/n1 + (1−θ)·FP/n0."""
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    taus = np.unique(p)
    loss = [theta * ((p < t) & (y == 1)).sum() / n1 + (1 - theta) * ((p >= t) & (y == 0)).sum() / n0 for t in taus]
    return float(taus[int(np.argmin(loss))])


class Platt:
    """Recalibrage logistique du score sur l'échelle logit."""

    @staticmethod
    def _u(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6).fit(self._u(p), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(self._u(np.asarray(p, float)))[:, 1]


def splits(s: pd.DataFrame, schema: str, h: int = 1):
    """Découpages entraînement / test. Pour les schémas temporels, une observation d'entraînement d'ordre k
    n'est retenue que si sa cible est connue à l'origine o, c'est-à-dire si k + h <= o (h : horizon de la cible)."""
    v = params()["validation"]
    fin, test_fin = v["fin_entrainement_fixe"], v["fin_test"]
    if schema == "fixe":
        te = np.where((s.annee > fin) & (s.annee <= test_fin))[0]
        o = s.ordre.values[te].min()
        yield np.where((s.annee <= fin) & (s.ordre + h <= o))[0], te
    elif schema == "glissante":
        for o in sorted(s.ordre[(s.annee > fin) & (s.annee <= test_fin)].unique()):
            yield np.where(s.ordre + h <= o)[0], np.where(s.ordre == o)[0]
    elif schema == "spatiale":
        for r in sorted(s.region.unique()):
            yield np.where(s.region != r)[0], np.where(s.region == r)[0]
    elif schema == "naive":
        cv = StratifiedKFold(v["naive_plis"], shuffle=True, random_state=params()["seed"])
        for tr, te in cv.split(s, s["_y"]):
            yield tr, te
    else:
        raise ValueError(schema)


def run(name: str, df: pd.DataFrame, feats: list[str], target: str | None = None, schema: str = "glissante",
        theta: float | None = None) -> dict:
    """Validation externe : réestimation, seuil et recalibrage sur chaque entraînement, prévision du test.
    La cible par défaut est celle de params.yaml (cible.nom)."""
    theta = params()["validation"]["theta"] if theta is None else theta
    target = target or params()["cible"]["nom"]
    s = df[df[target].notna()].reset_index(drop=True)
    s["_y"] = s[target].astype(int)
    X, y, g = s[feats].values.astype(float), s._y.values, s.province.values
    p = np.full(len(y), np.nan)
    cal, tau = p.copy(), p.copy()
    best, folds, platt = [], [], []
    for tr, te in splits(s, schema, horizon(target)):
        est, bp = fit_tuned(name, X[tr], y[tr], g[tr])
        p_in = cross_val_predict(clone(est), X[tr], y[tr], groups=g[tr], cv=inner_cv(), method="predict_proba")[:, 1]
        t = best_tau(y[tr], p_in, theta)
        pl = Platt().fit(p_in, y[tr])
        p[te] = est.predict_proba(X[te])[:, 1]
        cal[te] = pl.transform(p[te])
        tau[te] = t
        best.append(bp)
        folds.append((est, te))
        platt.append(dict(origine=int(s.ordre.values[te].min()), a=float(pl.lr.intercept_[0]),
                          b=float(pl.lr.coef_[0][0]), tau=float(t), n_train=int(len(tr)), e_train=int(y[tr].sum())))
    k = ~np.isnan(p)
    return dict(y=y[k], p=p[k], p_cal=cal[k], tau=tau[k], groups=g[k], rows=s[k].reset_index(drop=True),
                params=best, name=name, schema=schema, folds=folds, X=X, yall=y, keep=k, platt=platt, target=target)


def final_model(name: str, df: pd.DataFrame, feats: list[str], target: str | None = None) -> dict:
    """Modèle réestimé sur toutes les observations, avec son seuil et son recalibrage."""
    target = target or params()["cible"]["nom"]
    s = df[df[target].notna()].reset_index(drop=True)
    X, y, g = s[feats].values.astype(float), s[target].values.astype(int), s.province.values
    est, bp = fit_tuned(name, X, y, g)
    p_in = cross_val_predict(clone(est), X, y, groups=g, cv=inner_cv(), method="predict_proba")[:, 1]
    return dict(est=est, params=bp, tau=best_tau(y, p_in, params()["validation"]["theta"]),
                platt=Platt().fit(p_in, y), features=feats, n=len(y), entrees=int(y.sum()))
