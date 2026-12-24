"""Cibles, absence de fuite temporelle et fonctions de modélisation."""
import numpy as np
import pandas as pd

from secal.config import features
from secal.modeling import Platt, best_tau, splits
from secal.stats import boot


def test_echantillon_principal(table):
    s = table[table.entree_suivant.notna()]
    assert len(s) == 807
    assert int(s.entree_suivant.sum()) == 34


def test_cible_definie_hors_crise_seulement(table):
    assert table.loc[table.crise_ref == 1, "entree_suivant"].isna().all()


def test_cible_egale_crise_du_cycle_suivant(table):
    t = table.sort_values(["province", "ordre"])
    nxt = t.groupby("province").crise_ref.shift(-1)
    ok = t.entree_suivant.notna()
    assert (t.loc[ok, "entree_suivant"] == nxt[ok]).all()


def test_prix_2014_manquants(table):
    assert table.loc[table.annee == 2014, ["var_prix_mil", "var_prix_sorgho", "var_prix_mais"]].isna().all().all()


def test_validation_glissante_sans_fuite(table):
    s = table[table.entree_suivant.notna()].reset_index(drop=True)
    plis = list(splits(s, "glissante"))
    assert len(plis) == 6
    for tr, te in plis:
        # l'entraînement s'arrête au cycle précédent : sa cible (cycle t+1) est connue à la date du test
        assert s.ordre.iloc[tr].max() < s.ordre.iloc[te].min()
        assert s.ordre.iloc[te].nunique() == 1


def test_validation_spatiale_disjointe(table):
    s = table[table.entree_suivant.notna()].reset_index(drop=True)
    plis = list(splits(s, "spatiale"))
    assert len(plis) == 13
    for tr, te in plis:
        assert set(s.region.iloc[tr]).isdisjoint(s.region.iloc[te])


def test_variables_presentes(table):
    assert set(features()) <= set(table.columns)


def test_seuil_sarlin():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8])
    assert best_tau(y, p) == 0.6
    # θ élevé : on pénalise davantage les manqués, le seuil ne peut que baisser
    assert best_tau(y, p, 0.9) <= best_tau(y, p, 0.5)


def test_platt_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 300)
    y = (rng.uniform(size=300) < p).astype(int)
    q = Platt().fit(p, y).transform(np.sort(p))
    assert np.all(np.diff(q) >= -1e-12)
    assert ((q > 0) & (q < 1)).all()


def test_bootstrap_par_province_reproductible():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 5)
    y = (rng.uniform(size=100) < 0.3).astype(int)
    sc = {"a": y + rng.normal(0, 0.5, 100)}
    b1, b2 = boot(y, sc, g, B=50, seed=3), boot(y, sc, g, B=50, seed=3)
    assert np.array_equal(np.asarray(b1["a"]), np.asarray(b2["a"]))


def test_regle_part20_strict_differe():
    from secal.modeling import preparer
    df = pd.DataFrame(dict(annee=[2020, 2020], cycle=["mars", "novembre"], province="X", region="R",
                           part_phase35=[0.199995, 0.25], crise_part20=[1, 1], crise_part20_stricte=[0, 1],
                           crise_phasemax=[0, 1], var_prix_mil=0.0, var_prix_sorgho=0.0, var_prix_mais=0.0))
    assert preparer(panel=df, regle="part20").entree_suivant.isna().all()
    assert preparer(panel=df, regle="part20_stricte").entree_suivant.iloc[0] == 1


def test_horizon_deux_cycles_sans_fuite(table):
    """Cible à deux cycles : à l'origine o, l'entraînement ne contient que des observations d'ordre k <= o − 2."""
    s = table[table.entree_2cycles.notna()].reset_index(drop=True)
    for tr, te in splits(s, "glissante", h=2):
        assert s.ordre.iloc[tr].max() + 2 <= s.ordre.iloc[te].min()


def test_modifier_novembre_2021_ne_change_pas_les_cibles_apprises_en_mars_2021(table):
    """Modifier le statut de novembre 2021 ne doit changer aucune cible de l'entraînement de l'origine mars 2021."""
    from secal.modeling import preparer
    panel = pd.read_csv(__import__("secal.config", fromlist=["PROCESSED"]).PROCESSED / "panel.csv")
    o = (2021 - 2014) * 2  # mars 2021
    for cible, h in [("entree_suivant", 1), ("entree_2cycles", 2)]:
        a = preparer(panel=panel.copy())
        alt = panel.copy()
        m = (alt.annee == 2021) & (alt.cycle == "novembre")
        for c in ["crise_part20", "crise_part20_stricte", "crise_phasemax"]:
            alt.loc[m, c] = 1 - alt.loc[m, c]
        b = preparer(panel=alt)
        sa = a[a[cible].notna() & (a.ordre + h <= o)].set_index(["province", "ordre"])[cible]
        sb = b[b[cible].notna() & (b.ordre + h <= o)].set_index(["province", "ordre"])[cible]
        assert sa.equals(sb.reindex(sa.index))


def test_xgboost_poids_recalcule_a_chaque_ajustement():
    from sklearn.base import clone

    from secal.modeling import make
    X = np.random.default_rng(0).uniform(size=(60, 3))
    m = clone(make("xgb")).fit(X, (np.arange(60) < 6).astype(int))
    assert m.named_steps["m"].get_params()["scale_pos_weight"] == 9.0
    m.fit(X, (np.arange(60) < 20).astype(int))
    assert m.named_steps["m"].get_params()["scale_pos_weight"] == 2.0


def test_permutation_par_bloc_conserve_les_couples():
    from secal.evaluate import permuter_bloc
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(30, 5))
    out = permuter_bloc(X, [1, 3], rng.permutation(30))
    avant = {tuple(r) for r in X[:, [1, 3]]}
    apres = {tuple(r) for r in out[:, [1, 3]]}
    assert avant == apres
    assert np.array_equal(out[:, [0, 2, 4]], X[:, [0, 2, 4]])
