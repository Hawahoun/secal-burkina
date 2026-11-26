"""Intégrité du panel reconstruit depuis les données brutes."""
import numpy as np
import pandas as pd


def test_dimensions(panel):
    assert len(panel) == 943
    assert panel.province.nunique() == 45
    assert panel.region.nunique() == 13
    assert not panel.duplicated(["province", "annee", "cycle"]).any()


def test_cycles_manquants(panel):
    """45 provinces × 21 cycles = 945 ; la Léraba n'est pas analysée par le CH aux deux cycles de 2017."""
    assert panel.groupby(["annee", "cycle"]).ngroups == 21
    complet = pd.MultiIndex.from_product([sorted(panel.province.unique()),
                                          sorted(set(zip(panel.annee, panel.cycle)))])
    obs = set(zip(panel.province, zip(panel.annee, panel.cycle)))
    manquants = {(pr, c) for pr, c in complet if (pr, c) not in obs}
    assert len(complet) == 945
    assert manquants == {("Leraba", (2017, "mars")), ("Leraba", (2017, "novembre"))}


def test_regions_harmonisees(panel):
    assert "Boucle Du Mouhoun" not in set(panel.region)


def test_part35_bornee(panel):
    assert panel.part_phase35.between(0, 1).all()
    assert np.allclose(panel.part_phase35, panel.pop_phase35 / panel.population)


def test_regle_20_pourcent_avec_tolerance(panel):
    attendu = (panel.part_phase35 >= 0.20 - 1e-5).astype(int)
    assert (panel.crise == attendu).all()
    assert panel.crise.sum() == 98
    # la règle stricte ne peut que retirer des crises
    assert (panel.crise_part20_stricte <= panel.crise).all()


def test_pas_de_niveau_de_prix_dans_les_variables():
    from secal.config import features
    f = features()
    assert not any(v.startswith("prix_") for v in f), "seules les variations de prix sont admises"
    assert "phase" not in f and "crise" not in f


def test_retards_seulement_si_cycle_consecutif(panel):
    p = panel.sort_values(["province", "ordre"])
    prec_ok = p.groupby("province").ordre.shift(1) == p.ordre - 1
    assert p.loc[~prec_ok, "part35_lag1"].isna().all()
    assert np.allclose(p.loc[prec_ok, "part35_lag1"], p.groupby("province").part_phase35.shift(1)[prec_ok])
