"""Étape ingest : lecture des sources brutes (data/raw) et mise en tables intermédiaires (data/interim).

Sources : Cadre Harmonisé (CILSS, HDX), pluie CHIRPS et NDVI MODIS agrégés par le PAM, prix de détail du PAM,
événements ACLED. Chaque table est au niveau province (découpage antérieur à 2025).
"""
import pandas as pd

from secal.config import INTERIM, RAW, ensure_dirs, norm, params

CH_FILE = RAW / "cadre_harmonise" / "cadre_harmonise_caf_ipc_mars26.xlsx"
ACLED = {
    "violence": "burkina-faso_hrp_political_violence_events_and_fatalities_by_month-year_as-of-28oct2026.xlsx",
    "civils": "burkina-faso_hrp_civilian_targeting_events_and_fatalities_by_month-year_as-of-28oct2026.xlsx",
    "manif": "burkina-faso_hrp_demonstration_events_by_month-year_as-of-28oct2026.xlsx",
}
MOIS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                    "September", "October", "November", "December"], 1)}


def lire_ch(p: dict) -> pd.DataFrame:
    ch = pd.read_excel(CH_FILE)
    return ch[ch.adm0_name == p["donnees"]["pays"]].copy()


def ch_courant(b: pd.DataFrame) -> pd.DataFrame:
    """Situation courante agrégée par province : somme des sous-zones, phase maximale."""
    c = b[(b.chtype == "current") & b.exercise_label.isin(["Jan-May", "Sep-Dec"])].copy()
    c["cycle"] = c.exercise_label.map({"Jan-May": "mars", "Sep-Dec": "novembre"})
    g = c.groupby(["exercise_year", "cycle", "adm1_name", "adm2_name"]).agg(
        phase=("phase_class", "max"), pop_phase35=("phase35", "sum"), population=("population", "sum")).reset_index()
    return g.rename(columns={"exercise_year": "annee", "adm1_name": "region", "adm2_name": "province"})


def ch_projection(b: pd.DataFrame) -> pd.DataFrame:
    """Projection publiée au cycle de mars pour la soudure (juin-août)."""
    pj = b[(b.exercise_label == "Jan-May") & (b.chtype == "projected")]
    g = pj.groupby(["exercise_year", "adm2_name"])[["phase35", "population"]].sum()
    out = (g.phase35 / g.population).rename("part_proj").reset_index()
    return out.rename(columns={"exercise_year": "annee", "adm2_name": "province"})


def ch_soudure(b: pd.DataFrame) -> pd.DataFrame:
    """Situation courante de soudure (juin-août), analysée seulement certaines années."""
    s = b[(b.exercise_label == "Jun-Aug") & (b.chtype == "current")]
    g = s.groupby(["exercise_year", "adm2_name"])[["phase35", "population"]].sum()
    out = (g.phase35 / g.population).rename("part_obs").reset_index()
    return out.rename(columns={"exercise_year": "annee", "adm2_name": "province"})


def table_provinces(provinces_ch: pd.Series, p: dict) -> pd.DataFrame:
    """Correspondance code administratif (ACLED, PAM) -> nom de province du CH."""
    a = pd.read_excel(RAW / "conflits_acled" / ACLED["violence"], sheet_name="Data")
    pc = a[["Admin2 Pcode", "Admin2", "Admin1"]].drop_duplicates()
    nm = {norm(x): x for x in provinces_ch.unique()}
    alias = p["donnees"]["alias_provinces"]
    pc["province"] = pc.Admin2.map(lambda x: nm.get(alias.get(norm(x), norm(x))))
    if pc.province.isna().any():
        raise ValueError(f"Provinces ACLED non appariées : {pc[pc.province.isna()].Admin2.tolist()}")
    return pc.rename(columns={"Admin2 Pcode": "pcode", "Admin2": "nom_acled", "Admin1": "region_acled"})


def saison(fichiers: list[str], pmap: dict, valeur: str, normale: str, mois: tuple[int, int], agg: str) -> pd.DataFrame:
    """Agrège un indicateur décadaire du PAM (pluie, NDVI) sur une période de la saison."""
    df = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in fichiers], ignore_index=True)
    df = df[df.adm_level == 2].drop_duplicates(subset=["date", "PCODE"], keep="first").copy()
    df["province"] = df.PCODE.map(pmap)
    df = df[df.province.notna()]
    df["saison"] = df.date.dt.year
    sel = df[df.date.dt.month.between(*mois)]
    return sel.groupby(["province", "saison"])[[valeur, normale]].agg(agg)


def pluie(pmap: dict) -> pd.DataFrame:
    f = [RAW / "pluviometrie" / "bfa-rainfall-subnat-full.csv", RAW / "pluviometrie" / "bfa-rainfall-subnat-5ytd.csv"]
    jjas = saison(f, pmap, "rfh", "rfh_avg", (6, 9), "sum")
    jj = saison(f, pmap, "rfh", "rfh_avg", (6, 7), "sum")
    return pd.DataFrame({"pluie_cumul_jjas": jjas.rfh, "pluie_anomalie_jjas": jjas.rfh / jjas.rfh_avg,
                         "pluie_anomalie_jj": jj.rfh / jj.rfh_avg}).reset_index()


def ndvi(pmap: dict) -> pd.DataFrame:
    f = [RAW / "ndvi" / "bfa-ndvi-subnat-full.csv", RAW / "ndvi" / "bfa-ndvi-subnat-5ytd.csv"]
    a = saison(f, pmap, "vim", "vim_avg", (8, 9), "mean")
    return (a.vim / a.vim_avg).rename("ndvi_anomalie_as").reset_index()


def acled_mensuel(pmap: dict) -> pd.DataFrame:
    out = []
    for src, fname in ACLED.items():
        a = pd.read_excel(RAW / "conflits_acled" / fname, sheet_name="Data")
        a["province"] = a["Admin2 Pcode"].map(pmap)
        a["t"] = a.Year * 12 + a.Month.map(MOIS) - 1
        if "Fatalities" not in a:
            a["Fatalities"] = 0
        g = a.groupby(["province", "t"])[["Events", "Fatalities"]].sum().reset_index()
        g["source"] = src
        out.append(g)
    return pd.concat(out, ignore_index=True).rename(columns={"Events": "evenements", "Fatalities": "victimes"})


def prix_mensuel(provinces_ch: pd.Series, p: dict) -> pd.DataFrame:
    """Prix de détail (F CFA/kg) : moyenne mensuelle des marchés, par province et au niveau national."""
    f = RAW / "prix_marches" / "wfp_food_prices_bfa.csv"
    pr = pd.read_csv(f, skiprows=[1], parse_dates=["date"])
    pr = pr[(pr.pricetype == "Retail") & (pr.unit == "KG")].copy()
    nm = {norm(x): x for x in provinces_ch.unique()}
    alias = p["donnees"]["alias_provinces"]
    pr["province"] = pr.admin2.map(lambda x: nm.get(alias.get(norm(x), norm(x))))
    pr["t"] = pr.date.dt.year * 12 + pr.date.dt.month - 1
    out = []
    for grp, coms in p["variables"]["cereales"].items():
        s = pr[pr.commodity.isin(coms)]
        prov = s[s.province.notna()].groupby(["province", "t"]).price.mean().reset_index()
        nat = s.groupby("t").price.mean().reset_index().assign(province="__national__")
        out.append(pd.concat([prov, nat], ignore_index=True).assign(cereale=grp))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ensure_dirs()
    p = params()
    b = lire_ch(p)
    cour = ch_courant(b)
    prov = table_provinces(cour.province, p)
    pmap = dict(zip(prov.pcode, prov.province))
    tables = {
        "ch_courant": cour, "ch_projection": ch_projection(b), "ch_soudure": ch_soudure(b), "provinces": prov,
        "pluie": pluie(pmap), "ndvi": ndvi(pmap), "acled_mensuel": acled_mensuel(pmap),
        "prix_mensuel": prix_mensuel(cour.province, p),
    }
    for name, df in tables.items():
        df.to_csv(INTERIM / f"{name}.csv", index=False)
        print(f"{name:15s} {len(df):7d} lignes")


if __name__ == "__main__":
    main()
