"""Étape audit : contrôles de qualité des données demandés par le directeur de mémoire.

Produit reports/audit.json :
- appariement des marchés du PAM (relevés et marchés non rattachés à une province, par année et par céréale) ;
- sous-zones du Cadre Harmonisé (21 province-cycles) : populations additionnées et contrôle du double comptage ;
- effectifs des variables de prix (manquants, remplacement national, masquage de 2014, imputation) ;
- variations de prix de 2015 calculées à partir des niveaux de 2014 ;
- fenêtres incomplètes (prix sur 3 mois, décades de pluie et de NDVI) ;
- périodes de données mobilisées à chacune des six origines de test.
"""
import json

import numpy as np
import pandas as pd

from secal.config import INTERIM, PROCESSED, RAW, REPORTS, ensure_dirs, features, norm, params
from secal.ingest import CH_FILE
from secal.modeling import preparer

MOIS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def mois(t: int) -> str:
    return f"{MOIS_FR[t % 12]} {t // 12}"


def appariement_marches(p: dict) -> dict:
    pr = pd.read_csv(RAW / "prix_marches" / "wfp_food_prices_bfa.csv", skiprows=[1], parse_dates=["date"])
    pr = pr[(pr.pricetype == "Retail") & (pr.unit == "KG")].copy()
    prov_ch = pd.read_csv(INTERIM / "ch_courant.csv").province.unique()
    nm = {norm(x): x for x in prov_ch}
    alias = p["donnees"]["alias_provinces"]
    pr["province"] = pr.admin2.map(lambda x: nm.get(alias.get(norm(x), norm(x))))
    pr["annee"] = pr.date.dt.year
    out = {}
    for grp, coms in p["variables"]["cereales"].items():
        s = pr[pr.commodity.isin(coms) & (pr.annee >= p["donnees"]["premiere_annee"]) & (pr.annee <= 2024)]
        g = s.groupby("annee")
        out[grp] = {int(a): dict(releves=int(len(x)), releves_non_apparies=int(x.province.isna().sum()),
                                 marches=int(x.market.nunique()), marches_non_apparies=int(x[x.province.isna()].market.nunique()),
                                 provinces_couvertes=int(x.province.nunique()))
                    for a, x in g}
    na = pr[pr.province.isna()][["admin1", "admin2", "market"]].drop_duplicates()
    return dict(par_cereale=out, marches_non_apparies=na.to_dict("records"))


def sous_zones(p: dict) -> dict:
    ch = pd.read_excel(CH_FILE)
    b = ch[(ch.adm0_name == p["donnees"]["pays"]) & (ch.chtype == "current") &
           ch.exercise_label.isin(["Jan-May", "Sep-Dec"]) & (ch.exercise_year >= p["donnees"]["premiere_annee"])].copy()
    b["cycle"] = b.exercise_label.map({"Jan-May": "mars", "Sep-Dec": "novembre"})
    b["ordre"] = (b.exercise_year - p["donnees"]["premiere_annee"]) * 2 + (b.cycle == "novembre").astype(int)
    n = b.groupby(["ordre", "adm2_name"]).size()
    multi = n[n > 1].index
    single = b.groupby(["ordre", "adm2_name"]).filter(lambda x: len(x) == 1).set_index(["adm2_name", "ordre"]).population
    cas = []
    for o, pv in multi:
        x = b[(b.ordre == o) & (b.adm2_name == pv)]
        lab = x.adm2_5_name.fillna(x.adm3_name).fillna("(reste de la province)").tolist()
        # population de la même province au cycle à zone unique le plus proche
        voisins = single.loc[pv] if pv in single.index.get_level_values(0) else pd.Series(dtype=float)
        ref = None
        if len(voisins):
            k = int(np.argmin(np.abs(voisins.index.values - o)))
            ref = dict(ordre=int(voisins.index[k]), population=float(voisins.iloc[k]))
        tot = float(x.population.sum())
        cas.append(dict(annee=int(x.exercise_year.iloc[0]), cycle=x.cycle.iloc[0], province=pv, sous_zones=lab,
                        populations=[float(v) for v in x.population], phase35=[float(v) for v in x.phase35],
                        population_totale=tot, phase35_totale=float(x.phase35.sum()),
                        part35=float(x.phase35.sum() / tot),
                        plus_grande_sous_zone_sur_total=float(x.population.max() / tot),
                        reference_zone_unique=ref, rapport_reference=(tot / ref["population"]) if ref else None,
                        ligne_totale_presente=bool(any(np.isclose(v, tot - v, rtol=.01) for v in x.population))))
    return dict(n=len(cas), cas=cas)


def effectifs_prix(p: dict) -> dict:
    panel = pd.read_csv(PROCESSED / "panel.csv")
    df = preparer(p, panel=panel)
    tgt = p["cible"]["nom"]
    elig = df[df[tgt].notna()]
    out = {}
    for grp in p["variables"]["cereales"]:
        v, imp = f"var_prix_{grp}", f"prix_{grp}_impute"
        out[grp] = dict(
            panel=int(len(panel)),
            niveau_province_absent=int(panel[imp].sum()),
            niveau_province_absent_hors_2014=int(panel[imp][panel.annee > 2014].sum()),
            variation_calculable_avant_masquage=int(panel[v].notna().sum()),
            masquees_2014=int((panel.annee == 2014).sum()),
            variation_disponible_apres_masquage=int(df[v].notna().sum()),
            manquantes_modelisation=int(elig[v].isna().sum()),
            observations_modelisation=int(len(elig)),
            imputees_mediane_modelisation=int(elig[v].isna().sum()))
    # autres variables : manquants dans l'échantillon de modélisation (imputés par la médiane d'entraînement)
    autres = {f: int(elig[f].isna().sum()) for f in features(p) if elig[f].isna().any()}
    return dict(prix=out, manquants_modelisation=autres, n_modelisation=int(len(elig)))


def variations_2015(p: dict) -> dict:
    """Variations de 2015 : le niveau de référence (t0 − 12) tombe en 2014."""
    prix = pd.read_csv(INTERIM / "prix_mensuel.csv")
    panel = pd.read_csv(PROCESSED / "panel.csv")
    w = p["variables"]["fenetre_prix_mois"]
    mo = p["donnees"]["dates_analyse"]
    out = {}
    q = panel[panel.annee == 2015].copy()
    q["t0"] = q.annee * 12 + q.cycle.map(mo) - 1
    for grp in p["variables"]["cereales"]:
        s = prix[prix.cereale == grp]
        idx = {k: set(v.t) for k, v in s.groupby("province")}
        prov_courant = prov_ref = nat = 0
        for pv, t0, imp in zip(q.province, q.t0, q[f"prix_{grp}_impute"]):
            if imp:
                nat += 1
                continue
            prov_courant += 1
            if any(t in idx.get(pv, set()) for t in range(t0 - 12 - w, t0 - 12)):
                prov_ref += 1
        out[grp] = dict(obs_2015=int(len(q)), niveau_national=nat, niveau_province=prov_courant,
                        reference_2014_provinciale=prov_ref, reference_2014_absente=prov_courant - prov_ref,
                        variation_manquante=int(q[f"var_prix_{grp}"].isna().sum()))
    return out


def fenetres_incompletes(p: dict) -> dict:
    prix = pd.read_csv(INTERIM / "prix_mensuel.csv")
    panel = pd.read_csv(PROCESSED / "panel.csv")
    w = p["variables"]["fenetre_prix_mois"]
    mo = p["donnees"]["dates_analyse"]
    panel["t0"] = panel.annee * 12 + panel.cycle.map(mo) - 1
    out = {}
    for grp in p["variables"]["cereales"]:
        s = prix[(prix.cereale == grp) & (prix.province != "__national__")]
        idx = {k: set(v.t) for k, v in s.groupby("province")}
        cnt = {"0": 0, "1": 0, "2": 0, "3": 0}
        cnt_ref = {"0": 0, "1": 0, "2": 0, "3": 0}
        for pv, t0 in zip(panel.province, panel.t0):
            m = idx.get(pv, set())
            cnt[str(sum(t in m for t in range(t0 - w, t0)))] += 1
            cnt_ref[str(sum(t in m for t in range(t0 - 12 - w, t0 - 12)))] += 1
        out[f"prix_{grp}"] = dict(mois_observes_fenetre_courante=cnt, mois_observes_fenetre_reference=cnt_ref)
    for nom, fichiers, col, (m1, m2), attendu in [
            ("pluie_jjas", ["bfa-rainfall-subnat-full.csv", "bfa-rainfall-subnat-5ytd.csv"], "rfh", (6, 9), 12),
            ("ndvi_as", ["bfa-ndvi-subnat-full.csv", "bfa-ndvi-subnat-5ytd.csv"], "vim", (8, 9), 6)]:
        dossier = "pluviometrie" if nom.startswith("pluie") else "ndvi"
        df = pd.concat([pd.read_csv(RAW / dossier / f, parse_dates=["date"]) for f in fichiers], ignore_index=True)
        df = df[(df.adm_level == 2)].drop_duplicates(subset=["date", "PCODE"])
        df = df[df.date.dt.month.between(m1, m2) & (df.date.dt.year.between(p["donnees"]["premiere_annee"] - 1, 2023))]
        n = df.groupby(["PCODE", df.date.dt.year]).size()
        out[nom] = dict(attendu=attendu, saisons=int(len(n)), incompletes=int((n < attendu).sum()),
                        min=int(n.min()), max=int(n.max()))
    return out


def periodes_par_origine(p: dict) -> list[dict]:
    """Périodes couvertes par chaque source pour les six origines de test (dates conventionnelles du pipeline)."""
    v = p["validation"]
    mo = p["donnees"]["dates_analyse"]
    out = []
    for a in range(v["fin_entrainement_fixe"] + 1, v["fin_test"] + 1):
        for cyc in ["mars", "novembre"]:
            t0 = a * 12 + mo[cyc] - 1
            sa = a - 1 if cyc == "mars" else a
            w = p["variables"]["fenetre_prix_mois"]
            out.append(dict(
                origine=f"{cyc} {a}",
                ch_statut_courant=("janvier-mai " if cyc == "mars" else "septembre-décembre ") + str(a),
                prix=f"{mois(t0 - w)} – {mois(t0 - 1)} (référence : {mois(t0 - 12 - w)} – {mois(t0 - 13)})",
                acled=f"{mois(t0 - 12)} – {mois(t0 - 1)} (fenêtre de 3 mois : {mois(t0 - 3)} – {mois(t0 - 1)})",
                pluie=f"juin – septembre {sa} (juin – juillet {sa})",
                ndvi=f"août – septembre {sa}",
                cible=("statut de novembre " + str(a)) if cyc == "mars" else ("statut de mars " + str(a + 1))))
    return out


def main() -> None:
    ensure_dirs()
    p = params()
    R = dict(appariement_marches=appariement_marches(p), sous_zones=sous_zones(p), effectifs=effectifs_prix(p),
             variations_2015=variations_2015(p), fenetres=fenetres_incompletes(p), origines=periodes_par_origine(p))
    json.dump(R, open(REPORTS / "audit.json", "w"), indent=1, ensure_ascii=False)
    sz = R["sous_zones"]
    print(f"sous-zones : {sz['n']} cas ; marchés non appariés : {len(R['appariement_marches']['marches_non_apparies'])}")


if __name__ == "__main__":
    main()
