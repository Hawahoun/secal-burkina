"""Bootstrap par provinces et intervalles de confiance."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from secal.config import params


def boot(y, scores: dict, groups, B: int | None = None, fn=average_precision_score, seed: int | None = None) -> dict:
    """Rééchantillonne les provinces avec remise (les observations d'une province restent ensemble)."""
    B = params()["validation"]["bootstrap"] if B is None else B
    rng = np.random.default_rng(params()["seed"] if seed is None else seed)
    y, groups = np.asarray(y), np.asarray(groups)
    ids = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ids}
    out = {k: [] for k in scores}
    for _ in range(B):
        sel = np.concatenate([idx[g] for g in rng.choice(ids, len(ids), replace=True)])
        if y[sel].min() == y[sel].max():
            continue
        for k, sc in scores.items():
            out[k].append(fn(y[sel], np.asarray(sc)[sel]))
    return {k: np.asarray(v) for k, v in out.items()}


def ci(a) -> tuple[float, float]:
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def summary(r: dict) -> dict:
    """Métriques hors échantillon d'un résultat de modeling.run."""
    y, p = r["y"], r["p"]
    al = p >= r["tau"]
    return dict(n=int(len(y)), e=int(y.sum()), ap=float(average_precision_score(y, p)),
                auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, r["p_cal"])),
                det=int((al & (y == 1)).sum()), alerts=int(al.sum()), prec=float((al & (y == 1)).sum() / max(al.sum(), 1)))
