"""Étape build_panel : panel province × cycle, définition de la crise, cibles et zone d'insécurité.

Aucune information postérieure à la date d'analyse n'entre dans les variables : prix et violences sont pris
sur les mois qui précèdent la date conventionnelle du cycle, la pluie et le NDVI sur la dernière saison achevée.
"""
import numpy as np
import pandas as pd

from secal.config import INTERIM, PROCESSED, ensure_dirs, params


def fenetre(serie: pd.DataFrame, t0: int, w: int) -> pd.DataFrame:
    return serie[(serie.t >= t0 - w) & (serie.t < t0)]


def ajouter_prix(q: pd.DataFrame, prix: pd.DataFrame, p: dict) -> pd.DataFrame:
    w = p["variables"]["fenetre_prix_mois"]
    for grp in p["variables"]["cereales"]:
        s = prix[prix.cereale == grp]
        idx = {k: v for k, v in s.groupby("province")}
        nat = idx["__national__"]

        def niveau(df, t0):
            x = fenetre(df, t0, w)
            return x.price.mean() if len(x) else np.nan

        lvl, lvl1, imp = [], [], []
        for prov, t0 in zip(q.province, q.t0):
            df = idx.get(prov)
            a = niveau(df, t0) if df is not None else np.nan
            if np.isnan(a):
                imp.append(1)
                a, a1 = niveau(nat, t0), niveau(nat, t0 - 12)
            else:
                imp.append(0)
                a1 = niveau(df, t0 - 12)
            lvl.append(a)
            lvl1.append(a1)
        q[f"prix_{grp}_3m"] = lvl
        q[f"var_prix_{grp}"] = np.array(lvl) / np.array(lvl1) - 1
        q[f"prix_{grp}_impute"] = imp
    return q


def ajouter_conflits(q: pd.DataFrame, ac: pd.DataFrame, p: dict) -> pd.DataFrame:
    for src in ["civils", "manif", "violence"]:
        s = ac[ac.source == src]
        idx = {k: v for k, v in s.groupby("province")}
        for w in p["variables"]["fenetres_conflit_mois"]:
            ev, vi = [], []
            for prov, t0 in zip(q.province, q.t0):
                df = idx.get(prov)
                x = fenetre(df, t0, w) if df is not None else None
                ev.append(float(x.evenements.sum()) if x is not None else 0.0)
                vi.append(float(x.victimes.sum()) if x is not None else 0.0)
            q[f"{src}_evenements_{w}m"] = ev
            if src != "manif":
                q[f"{src}_victimes_{w}m"] = vi
    return q


def construire_panel(p: dict) -> pd.DataFrame:
    cour = pd.read_csv(INTERIM / "ch_courant.csv")
    q = cour[cour.annee >= p["donnees"]["premiere_annee"]].copy()
    q["region"] = q.region.replace(p["donnees"]["harmonisation_regions"])
    q["part_phase35"] = q.pop_phase35 / q.population
    mois = p["donnees"]["dates_analyse"]
    q["date_analyse"] = pd.to_datetime(dict(year=q.annee, month=q.cycle.map(mois), day=1)).dt.strftime("%Y-%m-%d")
    q["t0"] = q.annee * 12 + q.cycle.map(mois) - 1
    q["saison"] = np.where(q.cycle == "mars", q.annee - 1, q.annee)
    q = q.merge(pd.read_csv(INTERIM / "pluie.csv"), on=["province", "saison"], how="left")
    q = q.merge(pd.read_csv(INTERIM / "ndvi.csv"), on=["province", "saison"], how="left")
    q = ajouter_prix(q, pd.read_csv(INTERIM / "prix_mensuel.csv"), p)
    q = ajouter_conflits(q, pd.read_csv(INTERIM / "acled_mensuel.csv"), p)
    # définitions de la crise
    c = p["cible"]
    q["crise_part20"] = (q.part_phase35 >= c["seuil_part35"] - c["tolerance"]).astype(int)
    q["crise_part20_stricte"] = (q.part_phase35 >= c["seuil_part35"]).astype(int)
    q["crise_phasemax"] = (q.phase >= 3).astype(int)
    q["crise"] = q[{"part20": "crise_part20", "part20_stricte": "crise_part20_stricte",
                    "phasemax": "crise_phasemax"}[c["regle"]]]
    # décalages (cycle précédent seulement s'il est consécutif)
    q["ordre"] = (q.annee - p["donnees"]["premiere_annee"]) * 2 + (q.cycle == "novembre").astype(int)
    q = q.sort_values(["province", "ordre"]).reset_index(drop=True)
    g = q.groupby("province")
    prec = g.ordre.shift(1) == q.ordre - 1
    q["phase_lag1"] = np.where(prec, g.phase.shift(1), np.nan)
    q["part35_lag1"] = np.where(prec, g.part_phase35.shift(1), np.nan)
    q["crise_lag1"] = np.where(prec, g.crise.shift(1), np.nan)
    return q.drop(columns=["t0"])


def zone_insecurite(p: dict) -> pd.DataFrame:
    """H3 : provinces dont les événements de violence politique ACLED dépassent la médiane sur la période."""
    ac = pd.read_csv(INTERIM / "acled_mensuel.csv")
    a, b = p["interpretation"]["zone_insecurite"]["periode"]
    s = ac[(ac.source == "violence") & (ac.t >= a * 12) & (ac.t < (b + 1) * 12)]
    z = s.groupby("province").evenements.sum().rename("evenements").reset_index()
    z["mediane"] = z.evenements.median()
    z["zone"] = (z.evenements > z.mediane).astype(int)
    return z


def main() -> None:
    ensure_dirs()
    p = params()
    panel = construire_panel(p)
    panel.to_csv(PROCESSED / "panel.csv", index=False)
    z = zone_insecurite(p)
    z.to_csv(PROCESSED / "zone_insecurite.csv", index=False)
    print(f"panel : {len(panel)} observations, {panel.crise.sum()} en crise ({p['cible']['regle']}) ; "
          f"zone d'insécurité : {z.zone.sum()} provinces")


if __name__ == "__main__":
    main()
