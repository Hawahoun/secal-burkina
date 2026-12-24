"""Étape evaluate : validations externes, tests des hypothèses H1 à H3, interprétation SHAP,
comparaison à la projection du CH, prévision prospective, décision de déploiement et fiche du modèle."""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from secal import __version__
from secal.config import INTERIM, MODELS, PROCESSED, REPORTS, ROOT, ensure_dirs, features, params
from secal.modeling import preparer, run
from secal.stats import boot, ci, summary


def cles_str(o):
    """Convertit récursivement les clés de dictionnaire en chaînes (json n'accepte pas les tuples)."""
    if isinstance(o, dict):
        return {(" ".join(map(str, k)) if isinstance(k, tuple) else k if isinstance(k, (str, int, float, bool)) or k is None
                 else str(k)): cles_str(v) for k, v in o.items()}
    if isinstance(o, list):
        return [cles_str(v) for v in o]
    return o


def jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def permuter_bloc(Xt: np.ndarray, cols_idx: list[int], ordre: np.ndarray) -> np.ndarray:
    """Applique un même ordre de lignes à toutes les colonnes du bloc : les profils internes du bloc
    (par exemple les violences sur 3 et 12 mois d'une même province) restent cohérents."""
    out = Xt.copy()
    out[:, cols_idx] = Xt[ordre][:, cols_idx]
    return out


def perm_imp(r: dict, cols_idx: list[int], n: int, seed: int) -> tuple[float, float]:
    """Importance par permutation d'un bloc, hors échantillon, avec le modèle de chaque origine.
    Un seul ordre de lignes est tiré par bloc, origine et répétition, puis appliqué à toutes les colonnes du bloc."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(r["y"], r["p"])
    X, losses = r["X"], []
    for _ in range(n):
        pr = np.full(len(X), np.nan)
        for est, te in r["folds"]:
            Xt = permuter_bloc(X[te], cols_idx, rng.permutation(len(te)))
            pr[te] = est.predict_proba(Xt)[:, 1]
        losses.append(base - average_precision_score(r["y"], pr[r["keep"]]))
    return float(np.mean(losses)), float(np.std(losses))


def main() -> None:
    ensure_dirs()
    P = params()
    v, FEATS = P["variables"], features(P)
    ETAT, CLIM, MKT, SEC = v["etat"], v["climat"], v["marches"], v["securite"]
    seed, fin_fixe, fin_test = P["seed"], P["validation"]["fin_entrainement_fixe"], P["validation"]["fin_test"]
    R = {"version": __version__}

    p = preparer(P)
    zone = pd.read_csv(PROCESSED / "zone_insecurite.csv")
    p["zone"] = p.province.map(dict(zip(zone.province, zone.zone)))
    TGT = P["cible"]["nom"]
    R["cible"] = TGT
    s = p[p[TGT].notna()].reset_index(drop=True)

    # ---------- 1. Panel ----------
    y = s[TGT]
    test = (s.annee > fin_fixe) & (s.annee <= fin_test)
    pp = p.sort_values(["province", "ordre"])
    nxt = pp.groupby("province").crise_ref.shift(-1)
    ok = pp.groupby("province").ordre.shift(-1) == pp.ordre + 1
    R["panel"] = dict(obs_panel=len(p), crises=int(p.crise_ref.sum()), crises_phasemax=int(p.crise_phasemax.sum()),
                      crises_strict=int(p.crise_part20_stricte.sum()), obs=len(s), entrees=int(y.sum()),
                      n0=int((y == 0).sum()), freq=float(y.mean()), prov_entrees=int(s[y == 1].province.nunique()),
                      entrees_mars=int(y[s.cycle == "mars"].sum()), entrees_nov=int(y[s.cycle == "novembre"].sum()),
                      entrees_region=s[y == 1].region.value_counts().to_dict(),
                      zone_n_prov=int(zone.zone.sum()), zone_mediane=float(zone.mediane.iloc[0]),
                      train_obs=int((s.annee <= fin_fixe).sum()), train_e=int(y[s.annee <= fin_fixe].sum()),
                      test_obs=int(test.sum()), test_e=int(y[test].sum()),
                      persistance_statut=float((pp.crise_ref[ok] == nxt[ok]).mean()))
    R["medianes"] = {c: [float(s[y == 0][c].median()), float(s[y == 1][c].median())]
                     for c in ["part35", "pluie_anomalie_jjas", "ndvi_anomalie_as", "var_prix_mil",
                               "violence_evenements_12m", "civils_evenements_12m", "civils_victimes_12m"]}

    # ---------- 2. Validation à origine glissante ----------
    runs = {m: run(m, p, FEATS, schema="glissante") for m in ["logit", "rf", "xgb"]}
    rows, yt, gt = runs["rf"]["rows"], runs["rf"]["y"], runs["rf"]["groups"]
    pers = rows.part35.values
    sc = {"Persistance": pers, "logit": runs["logit"]["p"], "rf": runs["rf"]["p"], "xgb": runs["xgb"]["p"]}
    bt = boot(yt, sc, gt)
    T6 = {}
    for k, val in sc.items():
        if k == "Persistance":
            T6[k] = dict(n=len(yt), e=int(yt.sum()), ap=average_precision_score(yt, val), auc=roc_auc_score(yt, val),
                         brier=brier_score_loss(yt, val), det=int(((val > 0) & (yt == 1)).sum()), alerts=int((val > 0).sum()))
        else:
            T6[k] = summary(runs[k])
        T6[k]["ci"] = ci(bt[k])
    R["T6"], R["freq_test"] = T6, float(yt.mean())
    R["brier_brut_rf"] = float(brier_score_loss(yt, runs["rf"]["p"]))
    R["params_glissante"] = {m: runs[m]["params"] for m in runs}
    R["seuils_glissante"] = rows.assign(tau=runs["rf"]["tau"]).groupby(["annee", "cycle"]).tau.first()
    R["seuils_glissante"] = {f"{a} {c}": float(t) for (a, c), t in R["seuils_glissante"].items()}

    def dd(a, b):
        d = bt[a] - bt[b]
        return dict(est=float(average_precision_score(yt, sc[a]) - average_precision_score(yt, sc[b])),
                    ci=ci(d), pos=float((d > 0).mean()))
    R["H2"] = dict(rf_logit=dd("rf", "logit"), xgb_logit=dd("xgb", "logit"), rf_pers=dd("rf", "Persistance"),
                   xgb_pers=dd("xgb", "Persistance"))

    T10 = {}
    for lab, msk in [("mars", rows.cycle == "mars"), ("novembre", rows.cycle == "novembre"),
                     ("zone", rows.zone == 1), ("hors_zone", rows.zone == 0)]:
        msk = msk.values
        yy, pr = yt[msk], runs["rf"]["p"][msk]
        al = pr >= runs["rf"]["tau"][msk]
        T10[lab] = dict(n=int(msk.sum()), e=int(yy.sum()), ap_rf=average_precision_score(yy, pr),
                        ap_pers=average_precision_score(yy, pers[msk]), auc=roc_auc_score(yy, pr),
                        det=int((al & (yy == 1)).sum()), alerts=int(al.sum()))
        b2 = boot(yy, {"rf": pr, "pe": pers[msk]}, gt[msk])
        T10[lab]["ci_diff"], T10[lab]["pos"] = ci(b2["rf"] - b2["pe"]), float(((b2["rf"] - b2["pe"]) > 0).mean())
    R["T10"] = T10

    # Comparaison forêt / régression logistique : entrées manquées, quotas d'alertes identiques par cycle,
    # et écarts de précision moyenne en retirant successivement chaque origine.
    org = (rows.annee.astype(str) + " " + rows.cycle).values
    al = {m: runs[m]["p"] >= runs[m]["tau"] for m in ["rf", "logit", "xgb"]}
    manq = {m: rows.loc[(yt == 1) & ~al[m], ["annee", "cycle", "province"]].to_dict("records") for m in al}

    def top_cycle(score, quota):
        sel = np.zeros(len(score), bool)
        for o in np.unique(org):
            ix = np.where(org == o)[0]
            k = int(quota[o])
            sel[ix[np.argsort(-score[ix], kind="stable")[:k]]] = True
        return sel
    quotas = {}
    for ref in ["rf", "logit"]:
        q = {o: int(al[ref][org == o].sum()) for o in np.unique(org)}
        quotas[ref] = dict(quota=q, total=int(sum(q.values())),
                           det={m: int((top_cycle(runs[m]["p"], q) & (yt == 1)).sum()) for m in ["rf", "logit", "xgb"]}
                           | {"Persistance": int((top_cycle(pers, q) & (yt == 1)).sum())})
    loo = {}
    for o in np.unique(org):
        k = org != o
        loo[o] = dict(n=int(k.sum()), e=int(yt[k].sum()), retire_e=int(yt[~k].sum()),
                      rf=average_precision_score(yt[k], sc["rf"][k]), logit=average_precision_score(yt[k], sc["logit"][k]),
                      pers=average_precision_score(yt[k], pers[k]))
        loo[o]["rf_logit"], loo[o]["rf_pers"] = loo[o]["rf"] - loo[o]["logit"], loo[o]["rf"] - loo[o]["pers"]
    par_origine = {o: dict(n=int((org == o).sum()), e=int(yt[org == o].sum()),
                           alertes={m: int(al[m][org == o].sum()) for m in al},
                           seuil_rf=float(runs["rf"]["tau"][org == o][0])) for o in np.unique(org)}
    R["comparaison_rf_logit"] = dict(manquees=manq, quotas=quotas, sans_origine=loo, par_origine=par_origine)

    # Calibration : classes d'effectifs égaux, coefficients de Platt par origine, incertitude du gain de Brier.
    pc = runs["rf"]["p_cal"]
    cls = pd.qcut(pd.Series(pc).rank(method="first"), 5, labels=False).values
    R["calibration"] = dict(
        classes=[dict(classe=int(c + 1), n=int((cls == c).sum()), entrees=int(yt[cls == c].sum()),
                      p_min=float(pc[cls == c].min()), p_max=float(pc[cls == c].max()),
                      p_moy=float(pc[cls == c].mean()), p_brut_moy=float(runs["rf"]["p"][cls == c].mean()),
                      freq=float(yt[cls == c].mean())) for c in range(5)],
        platt=runs["rf"]["platt"])
    bb_ = boot(yt, {"brut": runs["rf"]["p"], "cal": pc}, gt, fn=brier_score_loss)
    R["calibration"]["brier"] = dict(brut=float(brier_score_loss(yt, runs["rf"]["p"])), cal=float(brier_score_loss(yt, pc)),
                                     gain_ci=ci(bb_["brut"] - bb_["cal"]), gain_pos=float(((bb_["brut"] - bb_["cal"]) > 0).mean()),
                                     tirages=int(len(bb_["brut"])))
    R["params_xgb_glissante"] = runs["xgb"]["params"]

    # ---------- 3. Projection du CH (cycles de mars) ----------
    proj = pd.read_csv(INTERIM / "ch_projection.csv")
    soud = pd.read_csv(INTERIM / "ch_soudure.csv")
    R["soudure_observee"] = sorted(soud.annee.unique().tolist())
    rm = rows.merge(proj, on=["annee", "province"], how="left")
    mm = (rm.cycle == "mars").values & rm.part_proj.notna().values
    ym = yt[mm]
    scm = {"proj": rm.part_proj.values[mm], "rf": runs["rf"]["p"][mm], "xgb": runs["xgb"]["p"][mm], "pers": pers[mm]}
    bm = boot(ym, scm, gt[mm])
    T9 = {k: dict(ap=average_precision_score(ym, val), auc=roc_auc_score(ym, val), ci=ci(bm[k])) for k, val in scm.items()}
    tol, seuil = P["cible"]["tolerance"], P["cible"]["seuil_part35"]
    T9["proj"].update(det=int(((scm["proj"] >= seuil) & (ym == 1)).sum()), alerts=int((scm["proj"] >= seuil).sum()))
    al = scm["rf"] >= runs["rf"]["tau"][mm]
    T9["rf"].update(det=int((al & (ym == 1)).sum()), alerts=int(al.sum()))
    T9.update(n=int(mm.sum()), e=int(ym.sum()))
    # À budget d'alertes égal : autant de signaux que la projection du CH, attribués aux scores les plus élevés,
    # soit sur l'ensemble des cycles de mars, soit cycle par cycle (nombre de signaux de la projection à chaque cycle).
    k = T9["proj"]["alerts"]
    cyc = rm.annee.values[mm]
    top = lambda sc, n, sel: np.argsort(-sc[sel], kind="stable")[:n]  # noqa: E731
    bud = {"k": k}
    for nom in ("rf", "pers"):
        det_g = int(ym[top(scm[nom], k, slice(None))].sum())
        det_c = 0
        for a in np.unique(cyc):
            sel = np.where(cyc == a)[0]
            n_a = int((scm["proj"][sel] >= seuil).sum())
            det_c += int(ym[sel][top(scm[nom], n_a, sel)].sum())
        bud[nom] = dict(det=det_g, prec=det_g / k, det_par_cycle=det_c)
    bud["proj"] = dict(det=T9["proj"]["det"], prec=T9["proj"]["det"] / k)
    T9["budget"] = bud
    T9["d_rf_proj"] = dict(est=T9["rf"]["ap"] - T9["proj"]["ap"], ci=ci(bm["rf"] - bm["proj"]),
                           pos=float(((bm["rf"] - bm["proj"]) > 0).mean()))
    T9["d_pers_proj"] = dict(est=T9["pers"]["ap"] - T9["proj"]["ap"], ci=ci(bm["pers"] - bm["proj"]))
    T9["d_xgb_proj"] = dict(est=T9["xgb"]["ap"] - T9["proj"]["ap"], ci=ci(bm["xgb"] - bm["proj"]),
                            pos=float(((bm["xgb"] - bm["proj"]) > 0).mean()))
    alx = scm["xgb"] >= runs["xgb"]["tau"][mm]
    T9["xgb"].update(det=int((alx & (ym == 1)).sum()), alerts=int(alx.sum()))
    R["T9"] = T9
    if len(soud):
        an = soud.annee.iloc[0]
        cmp_ = proj[proj.annee == an].set_index("province").part_proj.to_frame().join(
            soud[soud.annee == an].set_index("province").part_obs).dropna()
        cp, co = cmp_.part_proj >= seuil - tol, cmp_.part_obs >= seuil - tol
        R["soudure"] = dict(annee=int(an), n=len(cmp_), corr=float(cmp_.corr().iloc[0, 1]),
                            crise_proj=int(cp.sum()), crise_obs=int(co.sum()), accord=float((cp == co).mean()))

    # ---------- 4. Schémas de validation ----------
    T7 = {"glissante_rf": dict(**summary(runs["rf"]), ci=ci(bt["rf"]))}
    rfix = run("rf", p, FEATS, schema="fixe")
    T7["fixe_rf"] = dict(**summary(rfix), ci=ci(boot(rfix["y"], {"rf": rfix["p"]}, rfix["groups"])["rf"]))
    sp = {m: run(m, p, FEATS, schema="spatiale") for m in ["logit", "rf", "xgb"]}
    ys, gs = sp["rf"]["y"], sp["rf"]["groups"]
    order = sp["rf"]["rows"].set_index(["province", "ordre"]).index
    scs, alr = {}, {}
    for m in sp:
        idx = sp[m]["rows"].set_index(["province", "ordre"]).index
        scs[m] = pd.Series(sp[m]["p"], index=idx).reindex(order).values
        alr[m] = pd.Series(sp[m]["p"] >= sp[m]["tau"], index=idx).reindex(order).values
    scs["pers"] = sp["rf"]["rows"].part35.values
    bs = boot(ys, scs, gs)
    for m in ["logit", "rf", "xgb", "pers"]:
        rap = float(alr[m][ys == 1].mean()) if m != "pers" else float((scs[m][ys == 1] > 0).mean())
        T7["spatiale_" + m] = dict(n=len(ys), e=int(ys.sum()), ap=average_precision_score(ys, scs[m]),
                                   auc=roc_auc_score(ys, scs[m]), ci=ci(bs[m]), rappel=rap)
    rn = run("rf", p, FEATS, schema="naive")
    T7["naive_rf"] = dict(**summary(rn), ci=ci(boot(rn["y"], {"rf": rn["p"]}, rn["groups"])["rf"]))
    for k in ["glissante_rf", "fixe_rf", "naive_rf"]:
        T7[k]["rappel"] = T7[k]["det"] / T7[k]["e"]
    T7["freq_all"], T7["n_regions"] = float(ys.mean()), int(p.region.nunique())
    R["T7"] = T7

    # ---------- 5. Apport des sources (H1) ----------
    cyc = ["cycle_mars"] if v.get("cycle", True) else []
    blocks = {"etat": ETAT + cyc, "climat": ETAT + cyc + CLIM, "marches": ETAT + cyc + MKT, "securite": ETAT + cyc + SEC}
    rr = {k: run("rf", p, f, schema="glissante") for k, f in blocks.items()}
    scb = {k: rr[k]["p"] for k in rr}
    scb["complet"] = runs["rf"]["p"]
    bb = boot(yt, scb, gt)
    R["T8"] = {k: dict(ap=average_precision_score(yt, scb[k]), auc=roc_auc_score(yt, scb[k]), ci=ci(bb[k]),
                       diff=average_precision_score(yt, scb["complet"]) - average_precision_score(yt, scb[k]),
                       dci=ci(bb["complet"] - bb[k]), pos=float(((bb["complet"] - bb[k]) > 0).mean())) for k in blocks}

    # ---------- 6. Permutation par bloc ----------
    fi = {f: i for i, f in enumerate(FEATS)}
    blocs_perm = {"Sécurité": SEC, "État de départ": ETAT, "Climat": CLIM, "Marchés": MKT}
    if cyc:
        blocs_perm["Cycle"] = cyc
    R["perm"] = {k: perm_imp(runs["rf"], [fi[c] for c in cols], P["validation"]["permutations"], seed)
                 for k, cols in blocs_perm.items()}

    # ---------- 7. Modèle final, SHAP, H3 ----------
    fin = {m: joblib.load(MODELS / f"{m}.joblib") for m in ["logit", "rf", "xgb"]}
    R["final"] = {m: dict(params=fin[m]["params"], tau=fin[m]["tau"]) for m in fin}
    rf = fin["rf"]["est"]
    X = s[FEATS].values.astype(float)
    Xp = rf[:-1].transform(X)
    ex = shap.TreeExplainer(rf.named_steps["m"])
    sv = ex.shap_values(Xp)
    sv = sv[:, :, 1] if sv.ndim == 3 else sv[1]
    R["shap_base"] = float(np.ravel(ex.expected_value)[1])
    brut = rf.predict_proba(X)[:, 1]
    rec = R["shap_base"] + sv.sum(1)
    i0 = int(np.argmax(brut))
    R["shap_verification"] = dict(ecart_max=float(np.abs(rec - brut).max()), exemple=dict(
        province=str(s.province.iloc[i0]), annee=int(s.annee.iloc[i0]), cycle=str(s.cycle.iloc[i0]),
        base=R["shap_base"], somme_contributions=float(sv[i0].sum()), score_reconstruit=float(rec[i0]),
        score_brut=float(brut[i0])))
    R["shap_imp"] = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False).to_dict()
    bidx = {"État de départ": [fi[c] for c in ETAT + cyc], "Climat": [fi[c] for c in CLIM],
            "Marchés": [fi[c] for c in MKT], "Sécurité": [fi[c] for c in SEC]}
    tot = np.abs(sv).sum(1)
    share = pd.DataFrame({k: np.abs(sv[:, ix]).sum(1) / tot for k, ix in bidx.items()})
    signed = pd.DataFrame({k: sv[:, ix].sum(1) for k, ix in bidx.items()})
    rupt = P["interpretation"]["annee_rupture"]
    s["periode"] = np.where(s.annee >= rupt, f"{rupt}-{fin_test}", f"{P['donnees']['premiere_annee']}-{rupt - 1}")
    zt = s.zone.values == 1
    G = s.province.values
    H3 = dict(zone=float(share["Sécurité"][zt].mean()), hors=float(share["Sécurité"][~zt].mean()),
              n_zone=int(zt.sum()), n_hors=int((~zt).sum()))
    rng = np.random.default_rng(seed)
    ids = np.unique(G)
    gidx = {g: np.where(G == g)[0] for g in ids}
    d = []
    for _ in range(P["validation"]["bootstrap"]):
        sel = np.concatenate([gidx[g] for g in rng.choice(ids, len(ids), replace=True)])
        z, sh = zt[sel], share["Sécurité"].values[sel]
        if z.all() or (~z).all():
            continue
        d.append(sh[z].mean() - sh[~z].mean())
    H3.update(diff=H3["zone"] - H3["hors"], ci=ci(np.array(d)), pos=float((np.array(d) > 0).mean()), tirages=len(d))

    def h3_variante(zt_, B=P["validation"]["bootstrap"]):
        """Écart de part du bloc sécurité zone − hors zone, pondéré par observation et par province."""
        sh = share["Sécurité"].values
        prov = pd.DataFrame({"g": G, "z": zt_, "sh": sh}).groupby("g").agg(z=("z", "first"), sh=("sh", "mean"))
        rng_ = np.random.default_rng(seed)
        do, dp = [], []
        for _ in range(B):
            gs = rng_.choice(ids, len(ids), replace=True)
            sel = np.concatenate([gidx[g] for g in gs])
            z, x = zt_[sel], sh[sel]
            pz = prov.loc[gs]
            if z.all() or (~z).all():
                continue
            do.append(x[z].mean() - x[~z].mean())
            dp.append(pz.sh[pz.z].mean() - pz.sh[~pz.z].mean())
        return dict(n_prov_zone=int(prov.z.sum()), n_obs_zone=int(zt_.sum()),
                    obs=dict(diff=float(sh[zt_].mean() - sh[~zt_].mean()), ci=ci(np.array(do)), pos=float((np.array(do) > 0).mean())),
                    prov=dict(zone=float(prov.sh[prov.z].mean()), hors=float(prov.sh[~prov.z].mean()),
                              diff=float(prov.sh[prov.z].mean() - prov.sh[~prov.z].mean()), ci=ci(np.array(dp)),
                              pos=float((np.array(dp) > 0).mean())), tirages=len(do))
    ac = pd.read_csv(INTERIM / "acled_mensuel.csv")
    viol = ac[ac.source == "violence"]

    def zone_def(a, b, q):
        e = viol[(viol.t >= a * 12) & (viol.t < (b + 1) * 12)].groupby("province").evenements.sum()
        e = e.reindex(np.unique(G)).fillna(0)
        cut = e.quantile(q)
        return {pv: bool(val > cut) for pv, val in e.items()}
    variantes_zone = {"mediane_2018_2020": zone_def(2018, 2020, .5), "tercile_sup_2018_2020": zone_def(2018, 2020, 2 / 3),
                      "mediane_2016_2018": zone_def(2016, 2018, .5), "mediane_2019_2023": zone_def(2019, 2023, .5)}
    H3["sensibilite"] = {k: h3_variante(np.array([zz[g] for g in G])) for k, zz in variantes_zone.items()}
    H3["sensibilite"]["anciennes_regions"] = h3_variante(s.region.isin(P["interpretation"]["ancienne_zone"]).values)
    H3["groupes"] = {f"{zl}|{per}": dict(n=int(((zt == zv) & (s.periode.values == per)).sum()),
                                         share=share[(zt == zv) & (s.periode.values == per)].mean().to_dict(),
                                         signed=signed[(zt == zv) & (s.periode.values == per)].mean().to_dict())
                     for zl, zv in [("zone", True), ("hors", False)] for per in sorted(s.periode.unique())}
    R["H3"] = H3
    old = s.region.isin(P["interpretation"]["ancienne_zone"]).values
    R["H3_ancienne"] = dict(zone=float(share["Sécurité"][old].mean()), hors=float(share["Sécurité"][~old].mean()))

    # ---------- 8. Prévision prospective et décision ----------
    last_o = p.ordre.max()
    last = p[(p.ordre == last_o) & (p.crise_ref == 0)].copy()
    last["score"] = rf.predict_proba(last[FEATS].values.astype(float))[:, 1]
    last["proba"] = fin["rf"]["platt"].transform(last.score.values)
    last["alerte"] = (last.score >= fin["rf"]["tau"]).astype(int)
    last.sort_values("proba", ascending=False)[["annee", "cycle", "province", "region", "score", "proba", "alerte"]] \
        .to_csv(REPORTS / "prevision_prospective.csv", index=False)
    R["prospectif"] = last.sort_values("proba", ascending=False)[["province", "region", "proba", "score"]].head(10).to_dict("records")
    R["prospectif_n"], R["prospectif_alertes"] = int(len(last)), int(last.alerte.sum())
    lo, freq, ap, ap_p = T6["rf"]["ci"][0], R["freq_test"], T6["rf"]["ap"], T6["Persistance"]["ap"]
    R["deploiement"] = dict(decision="GO" if (lo > freq and ap >= ap_p) else "NO-GO", borne_inf=lo, frequence=freq,
                            pr_auc=ap, pr_auc_persistance=ap_p)

    # ---------- Sorties ----------
    json.dump(cles_str(R), open(REPORTS / "resultats.json", "w"), indent=1, ensure_ascii=False, default=jsonable)
    metrics = dict(pr_auc_rf=T6["rf"]["ap"], pr_auc_logit=T6["logit"]["ap"], pr_auc_xgb=T6["xgb"]["ap"],
                   pr_auc_persistance=T6["Persistance"]["ap"], pr_auc_ic_bas=lo, frequence_test=freq,
                   brier_rf=T6["rf"]["brier"], entrees_detectees=T6["rf"]["det"], alertes=T6["rf"]["alerts"],
                   h3_ecart_securite=H3["diff"], decision=R["deploiement"]["decision"])
    json.dump(metrics, open(REPORTS / "metrics.json", "w"), indent=1, default=jsonable)
    pred = rows[["annee", "cycle", "province", "region", "zone", "part35"]].copy()
    for m in runs:
        pred[f"p_{m}"] = runs[m]["p"]
    pred["p_cal_rf"], pred["tau_rf"], pred["y"] = runs["rf"]["p_cal"], runs["rf"]["tau"], yt
    pred.to_csv(REPORTS / "predictions_test.csv", index=False)
    np.savez_compressed(REPORTS / "shap.npz", sv=sv, Xp=Xp, features=np.array(FEATS))
    s[["annee", "cycle", "province", "region", "zone", "periode"]].join(share.add_prefix("part_")).join(
        signed.add_prefix("signe_")).to_csv(REPORTS / "shap_blocs.csv", index=False)
    fiche_modele(R, P)
    print(json.dumps(metrics, indent=1, default=jsonable))


def fiche_modele(R: dict, P: dict) -> None:
    T6, rf = R["T6"], R["T6"]["rf"]

    def ligne(nom, t):
        ic = f"[{t['ci'][0]:.2f} ; {t['ci'][1]:.2f}]"
        return f"| {nom} | {t['ap']:.3f} {ic} | {t['auc']:.3f} | {t['det'] / t['e']:.2f} | {t['det'] / max(t['alerts'], 1):.2f} |"
    f = R["final"]["rf"]
    txt = f"""# Fiche du modèle : forêt aléatoire d'alerte précoce (secal-burkina)

*Générée par `dvc repro` (étape evaluate) – version {R['version']}, {date.today().isoformat()}.*

## Usage prévu
Classer les provinces du Burkina Faso selon leur risque d'**entrée en crise** (au moins 20 % de la population en
phase 3 ou plus du Cadre Harmonisé) au cycle suivant, pour orienter l'analyse des experts entre deux cycles.
Ce n'est pas un substitut aux analyses du Cadre Harmonisé.

## Données
Panel mars 2014 - mars 2024 : {R['panel']['obs']} observations hors crise, {R['panel']['entrees']} entrées en crise.
Sources : Cadre Harmonisé (CILSS), CHIRPS, NDVI MODIS (PAM), prix du PAM, ACLED (plateforme HDX).

## Performances hors échantillon (validation temporelle à origine glissante, test 2021-{P['validation']['fin_test']})
Fréquence des entrées dans le test : {R['freq_test']:.3f}.

| Modèle | PR-AUC [IC 95 %] | AUC | Rappel | Précision |
| --- | --- | --- | --- | --- |
{ligne('Régression logistique', T6['logit'])}
{ligne('Forêt aléatoire', rf)}
{ligne('XGBoost', T6['xgb'])}
{ligne('Persistance (référence)', T6['Persistance'])}

## Modèle déployé
Forêt aléatoire, hyperparamètres {f['params']}, seuil d'alerte τ = {f['tau']:.4f}, probabilités recalibrées (Platt).

## Décision de déploiement : **{R['deploiement']['decision']}**
Critère fixé avant estimation : borne inférieure de l'IC à 95 % de la PR-AUC ({R['deploiement']['borne_inf']:.2f})
supérieure à la fréquence des entrées ({R['deploiement']['frequence']:.3f}) et PR-AUC au moins égale à celle de la
persistance ({R['deploiement']['pr_auc_persistance']:.3f}).

## Limites
- Peu d'événements ({R['panel']['entrees']}) et aucune crise avant 2018 : incertitude élevée.
- La projection du CH porte sur juin-août, la cible sur octobre-décembre : comparaison défavorable à la projection.
- Données ACLED dépendantes de la couverture médiatique ; déplacements de population non mesurés.
- Découpage administratif antérieur à 2025 ; contributions SHAP prédictives, non causales.

## Mise à jour
À chaque nouveau cycle du CH : `dvc add data/raw`, `dvc repro`, `dvc metrics diff`.
"""
    open(ROOT / "MODEL_CARD.md", "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
