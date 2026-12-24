"""Étape figures : figures 4 à 14 du mémoire, à partir des sorties de evaluate."""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from secal.config import FIGURES, PROCESSED, RAW, REPORTS, ensure_dirs, params
from secal.modeling import preparer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})
COL = {"État de départ": "#555555", "Climat": "#2a9d8f", "Marchés": "#e9c46a", "Sécurité": "#c0392b", "Cycle": "#8c6bb1"}
LAB = {"part35": "Part en phase 3-5 (cycle courant)", "part35_lag1": "Part en phase 3-5 (cycle précédent)",
       "pluie_anomalie_jjas": "Anomalie de pluie juin-sept.", "pluie_anomalie_jj": "Anomalie de pluie juin-juil.",
       "ndvi_anomalie_as": "Anomalie de NDVI août-sept.", "var_prix_mil": "Variation du prix du mil",
       "var_prix_sorgho": "Variation du prix du sorgho", "var_prix_mais": "Variation du prix du maïs",
       "violence_evenements_3m": "Violences politiques, événements (3 mois)",
       "violence_victimes_3m": "Violences politiques, victimes (3 mois)",
       "violence_evenements_12m": "Violences politiques, événements (12 mois)",
       "violence_victimes_12m": "Violences politiques, victimes (12 mois)",
       "civils_evenements_3m": "Violences contre les civils, événements (3 mois)",
       "civils_victimes_3m": "Violences contre les civils, victimes (3 mois)",
       "civils_evenements_12m": "Violences contre les civils, événements (12 mois)",
       "civils_victimes_12m": "Violences contre les civils, victimes (12 mois)",
       "cycle_mars": "Cycle de mars (1) ou de novembre (0)"}
CHEF = {"Bale": "Boromo", "Banwa": "Solenzo", "Mouhoun": "Dedougou", "Kadiogo": "Ouagadougou", "Bougouriba": "Diebougou",
        "Ioba": "Dano", "Noumbiel": "Batie", "Poni": "Gaoua", "Gourma": "Fada-Ngourma", "Kompienga": "Pama",
        "Houet": "Bobo-Dioulasso", "Kenedougou": "Orodara", "Tuy": "Hounde", "Bam": "Kongoussi", "Namentenga": "Boulsa",
        "Sanmatenga": "Kaya", "Oudalan": "Gorom-Gorom", "Seno": "Dori", "Yagha": "Sebba", "Boulgou": "Tenkodogo",
        "Koulpelogo": "Ouargaye", "Kouritenga": "Koupela", "Boulkiemde": "Koudougou", "Sanguie": "Reo", "Sissili": "Leo",
        "Ziro": "Sapouy", "Bazega": "Kombissiri", "Nahouri": "Po", "Zoundweogo": "Manga", "Ganzourgou": "Zorgho",
        "Kourweogo": "Bousse", "Oubritenga": "Ziniare", "Gnagna": "Bogande", "Komonjdjari": "Gayeri", "Soum": "Djibo",
        "Kossi": "Nouna", "Nayala": "Toma", "Sourou": "Tougan", "Comoe": "Banfora", "Leraba": "Sindou",
        "Tapoa": "Diapaga", "Loroum": "Titao", "Passore": "Yako", "Yatenga": "Ouahigouya", "Zondoma": "Goursi"}


GEO = RAW.parent / "geo" / "provinces_gadm.geojson"
ALIAS_GADM = {"komandjoari": "Komonjdjari"}


def _norm(x: str) -> str:
    import unicodedata
    x = unicodedata.normalize("NFKD", x)
    return "".join(c for c in x if not unicodedata.combining(c)).lower().replace("-", "").replace(" ", "")


def contours() -> dict:
    """Polygones des 45 provinces (GADM), indexés par le nom de province du panel."""
    if not GEO.exists():
        return {}
    g = json.load(open(GEO, encoding="utf-8"))
    noms = {_norm(pr): pr for pr in CHEF}
    out = {}
    for f in g["features"]:
        n = _norm(f["properties"]["NAME_2"])
        pr = ALIAS_GADM.get(n) or noms.get(n)
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        out[pr] = [np.asarray(poly[0]) for poly in polys]
    return out


def centre(rings) -> tuple:
    """Point d'étiquette : centre de gravité du plus grand anneau."""
    r = max(rings, key=len)
    x, y = r[:, 0], r[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]
    A = a.sum() / 2
    return (((x[:-1] + x[1:]) * a).sum() / (6 * A), ((y[:-1] + y[1:]) * a).sum() / (6 * A))


def carte(ax, POLY, valeurs: dict, cmap, vmin, vmax, vide="#eeeeee"):
    """Carte choroplèthe : provinces colorées selon valeurs, les autres en gris clair."""
    from matplotlib.collections import PolyCollection
    cm = plt.get_cmap(cmap)
    for pr, rings in POLY.items():
        v_ = valeurs.get(pr)
        fc = vide if v_ is None or np.isnan(v_) else cm((v_ - vmin) / (vmax - vmin))
        ax.add_collection(PolyCollection(rings, facecolors=[fc] * len(rings), edgecolors="#666666", linewidths=.35))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(vmin, vmax))
    return sm


def etiquettes(ax, pts: dict, textes: dict, fs=5.6):
    """Étiquettes avec halo blanc, déplacées si elles chevauchent une étiquette déjà placée (algorithme glouton)."""
    import matplotlib.patheffects as pe
    fig = ax.figure
    bb = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ux = (x1 - x0) / (bb.width * fig.get_figwidth())     # degrés par pouce
    uy = (y1 - y0) / (bb.height * fig.get_figheight())
    cw, ch = .55 * fs / 72 * ux, 1.5 * fs / 72 * uy         # largeur d'un caractère, hauteur d'une ligne
    places = []
    for pr, t in textes.items():
        x, y = pts[pr]
        w = cw * len(t) + cw
        cands = [(0, 0)] + [(kx * w * .6, ky * ch) for r in (1, 2, 3) for kx, ky in
                            [(0, r), (0, -r), (r, 0), (-r, 0), (r, r), (-r, r), (r, -r), (-r, -r)]]
        for ox, oy in cands:
            cx, cy = x + ox, y + oy
            if all(abs(cx - px) > (w + pw) / 2 or abs(cy - py) > ch for px, py, pw in places):
                break
        places.append((cx, cy, w))
        if (cx, cy) != (x, y):
            ax.plot([x, cx], [y, cy], c="#333333", lw=.4, zorder=4)
        ax.text(cx, cy, t, fontsize=fs, ha="center", va="center", zorder=5,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])


def coords() -> dict:
    cap = pd.read_excel(RAW / "limites_admin" / "bfa_admin_boundaries.xlsx", sheet_name="bfa_admincapitals")
    cap = cap[cap.adm_p_lvl == 2].assign(name=lambda d: d.name.str.strip()).set_index("name")[["x_coord", "y_coord"]]
    return {pr: cap.loc[c].values for pr, c in CHEF.items()}


def main() -> None:
    ensure_dirs()
    P = params()
    R = json.load(open(REPORTS / "resultats.json", encoding="utf-8"))
    pred = pd.read_csv(REPORTS / "predictions_test.csv")
    zone = pd.read_csv(PROCESSED / "zone_insecurite.csv")
    p = preparer(P)
    p["zone"] = p.province.map(dict(zip(zone.province, zone.zone)))
    s = p[p.entree_suivant.notna()]
    XY = coords()
    v = P["variables"]

    # Figure 4
    g = p.groupby("ordre").agg(n=("crise_ref", "sum"), pop=("pop_phase35", "sum"), annee=("annee", "first"), cycle=("cycle", "first"))
    lab = [f"{a} {'mar' if c == 'mars' else 'nov'}" for a, c in zip(g.annee, g.cycle)]
    fig, ax = plt.subplots(figsize=(7.2, 3))
    ax.bar(range(len(g)), g.n, color="#c0392b", alpha=.85, label="Provinces en crise")
    ax.set_ylabel("Provinces en crise")
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(range(len(g)), g["pop"] / 1e6, color="#333", marker="o", ms=3, label="Population en phase 3-5")
    ax2.set_ylabel("Population en phase 3-5 (millions)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    fig.savefig(FIGURES / "fig04_crises.png")
    plt.close()

    # Figure 5 : carte choroplèthe (contours GADM) ; repli sur les chefs-lieux si le fond de carte est absent
    POLY = contours()
    zmap = dict(zip(zone.province, zone.zone))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, (lo, hi, t) in zip(axs, [(2014, 2018, "2014-2018"), (2019, 2024, "2019-2024")]):
        f = p[(p.annee >= lo) & (p.annee <= hi)].groupby("province").crise_ref.mean()
        if POLY:
            sm = carte(ax, POLY, f.to_dict(), "OrRd", 0, 1)
            pts = {pr: centre(r) for pr, r in POLY.items()}
            for pr in f.index:
                if zmap[pr] == 1:
                    ax.scatter(*pts[pr], marker="x", s=10, c="k", linewidth=.6, zorder=3)
            if hi == 2024:
                etiquettes(ax, pts, {pr: pr for pr in f[f >= .5].sort_values(ascending=False).index})
        else:
            for pr, val in f.items():
                x, y = XY[pr]
                sm = ax.scatter(x, y, s=40 + 260 * val, c=[val], cmap="OrRd", vmin=0, vmax=1, edgecolor="k", linewidth=.5)
        ax.set_title(t)
    fig.colorbar(sm, ax=axs, fraction=.03, pad=.02, shrink=.75).set_label("Part des cycles en crise")
    fig.savefig(FIGURES / "fig05_carte_crises.png")
    plt.close()

    # Figure 6
    y = s.entree_suivant.values
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.5))
    for ax, (c, t, lg) in zip(axs, [("part35", "Part en phase 3-5", False),
                                    ("civils_evenements_12m", "Violences contre les civils\n(12 mois, log(1 + x))", True),
                                    ("ndvi_anomalie_as", "Anomalie de NDVI août-sept.", False)]):
        d = [s[c][y == 0].dropna(), s[c][y == 1].dropna()]
        if lg:
            d = [np.log1p(x) for x in d]
        bp = ax.boxplot(d, widths=.5, patch_artist=True, showfliers=False)
        for b_, col in zip(bp["boxes"], ["#bbbbbb", "#c0392b"]):
            b_.set_facecolor(col)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Pas d'entrée", "Entrée"])
        ax.set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig06_distributions.png")
    plt.close()

    # Figure 7
    yt = pred.y.values
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3))
    for k, nm, col in [("p_rf", "Forêt aléatoire", "#c0392b"), ("p_xgb", "XGBoost", "#e67e22"),
                       ("p_logit", "Régression logistique", "#2a9d8f"), ("part35", "Persistance", "#555")]:
        pr, rc, _ = precision_recall_curve(yt, pred[k])
        fp, tp, _ = roc_curve(yt, pred[k])
        axs[0].step(rc, pr, where="post", color=col, label=f"{nm} ({average_precision_score(yt, pred[k]):.2f})")
        axs[1].plot(fp, tp, color=col)
    axs[0].axhline(yt.mean(), ls=":", c="grey")
    axs[1].plot([0, 1], [0, 1], ls=":", c="grey")
    axs[0].set_xlabel("Rappel")
    axs[0].set_ylabel("Précision")
    axs[0].legend(fontsize=7, frameon=False)
    axs[1].set_xlabel("Taux de faux positifs")
    axs[1].set_ylabel("Taux de vrais positifs")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig07_pr_roc.png")
    plt.close()

    # Figure 8
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    for c, nm, col in [("p_rf", "Score brut", "#bbbbbb"), ("p_cal_rf", "Recalibré (Platt)", "#c0392b")]:
        fy, mp = calibration_curve(yt, pred[c], n_bins=5, strategy="quantile")
        ax.plot(mp, fy, marker="o", color=col, label=nm)
    ax.plot([0, 1], [0, 1], ls=":", c="grey")
    ax.set_xlabel("Probabilité prévue")
    ax.set_ylabel("Fréquence observée")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIGURES / "fig08_calibration.png")
    plt.close()

    # Figure 9
    T8, H2, T9 = R["T8"], R["H2"], R["T9"]
    rows_ = [("H1 – Toutes les sources vs état seul", T8["etat"]["diff"], T8["etat"]["dci"]),
             ("H1 – Toutes les sources vs climat (+ état)", T8["climat"]["diff"], T8["climat"]["dci"]),
             ("H1 – Toutes les sources vs marchés (+ état)", T8["marches"]["diff"], T8["marches"]["dci"]),
             ("H1 – Toutes les sources vs sécurité (+ état)", T8["securite"]["diff"], T8["securite"]["dci"]),
             ("H2a – Forêt aléatoire vs régression logistique", H2["rf_logit"]["est"], H2["rf_logit"]["ci"]),
             ("H2a – XGBoost vs régression logistique", H2["xgb_logit"]["est"], H2["xgb_logit"]["ci"]),
             ("H2b – Forêt aléatoire vs persistance", H2["rf_pers"]["est"], H2["rf_pers"]["ci"]),
             ("H2b – XGBoost vs persistance", H2["xgb_pers"]["est"], H2["xgb_pers"]["ci"]),
             ("H2b – Forêt aléatoire vs projection du CH (cycles de mars)", T9["d_rf_proj"]["est"], T9["d_rf_proj"]["ci"]),
             ("H2b – XGBoost vs projection du CH (cycles de mars)", T9["d_xgb_proj"]["est"], T9["d_xgb_proj"]["ci"]),
             ("H2b – Persistance vs projection du CH (cycles de mars)", T9["d_pers_proj"]["est"], T9["d_pers_proj"]["ci"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    for i, (lb, e, (a, b)) in enumerate(rows_[::-1]):
        col = "#c0392b" if (a > 0 or b < 0) else "#999"
        ax.plot([a, b], [i, i], c=col, lw=2)
        ax.plot(e, i, "o", c=col, ms=6)
    ax.axvline(0, c="k", lw=.8)
    ax.set_yticks(range(len(rows_)))
    ax.set_yticklabels([r[0] for r in rows_[::-1]], fontsize=7)
    ax.set_xlabel("Écart de PR-AUC (IC à 95 %, bootstrap par provinces)")
    ax.grid(alpha=.3)
    fig.savefig(FIGURES / "fig09_ecarts.png")
    plt.close()

    # Figure 10
    import shap
    z = np.load(REPORTS / "shap.npz", allow_pickle=True)
    sv, Xp, feats = z["sv"], z["Xp"], list(z["features"])
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values()

    def blk(f):
        return ("État de départ" if f in v["etat"] else "Climat" if f in v["climat"] else
                "Marchés" if f in v["marches"] else "Sécurité" if f in v["securite"] else "Cycle")
    fig = plt.figure(figsize=(9, 4.4))
    ax1 = fig.add_axes([0.25, 0.12, 0.21, 0.84])
    ax1.barh([LAB.get(f, f) for f in imp.index], imp.values, color=[COL[blk(f)] for f in imp.index])
    ax1.tick_params(labelsize=8)
    ax1.set_xlabel("Moyenne de |contribution|", fontsize=8.5)
    ax2 = fig.add_axes([0.71, 0.12, 0.24, 0.84])
    plt.sca(ax2)
    top = imp.index[::-1][:8]
    ii = [feats.index(f) for f in top]
    shap.summary_plot(sv[:, ii], Xp[:, ii], feature_names=[LAB.get(f, f) for f in top], show=False, plot_size=None,
                      color_bar=False)
    ax2.tick_params(labelsize=8)
    ax2.set_xlabel("Contribution au score brut de la forêt", fontsize=8.5)
    cax = fig.add_axes([0.965, 0.25, 0.008, 0.55])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=shap.plots.colors.red_blue), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["Faible", "Élevée"], fontsize=6.5)
    cb.set_label("Valeur de la variable", fontsize=7)
    cb.outline.set_visible(False)
    fig.savefig(FIGURES / "fig10_shap.png")
    plt.close("all")

    # Figure 11 (le cycle n'est pas mesurable par permutation en origine glissante)
    PI = {k: val for k, val in R["perm"].items() if k != "Cycle"}
    ks = sorted(PI, key=lambda k: PI[k][0])
    fig, ax = plt.subplots(figsize=(4.4, 2))
    ax.barh(ks, [PI[k][0] for k in ks], xerr=[PI[k][1] for k in ks], color=[COL[k] for k in ks])
    ax.axvline(0, c="k", lw=.7)
    ax.set_xlabel("Baisse de PR-AUC (bloc permuté d’un seul tenant)")
    fig.savefig(FIGURES / "fig11_permutation.png")
    plt.close()

    # Figure 12
    G = R["H3"]["groupes"]
    pers_ = sorted({k.split("|")[1] for k in G}, reverse=True)
    order = [(f"{z_}|{pe}", f"{'Zone d’insécurité' if z_ == 'zone' else 'Hors zone'}, {pe}") for z_ in ["zone", "hors"] for pe in pers_]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (k, lb) in enumerate(order[::-1]):
        left = 0
        for b_ in ["État de départ", "Climat", "Marchés", "Sécurité"]:
            val = G[k]["share"][b_]
            ax.barh(i, val, left=left, color=COL[b_], label=b_ if i == 0 else None)
            left += val
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o[1] for o in order[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Part moyenne de |SHAP| par bloc (le bloc état de départ inclut le cycle)")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=7)
    fig.savefig(FIGURES / "fig12_blocs_zone.png")
    plt.close()

    # Figure 13
    rows = pred.copy()
    rows["lab"] = rows.annee.astype(str) + " " + rows.cycle.map({"mars": "mar", "novembre": "nov"})
    cols = sorted(rows.lab.unique(), key=lambda t: (int(t[:4]), t[5:] == "nov"))
    mx = rows.groupby("province").p_cal_rf.max().sort_values(ascending=False)
    provs = list(mx.index[:20])
    provs = list(dict.fromkeys(provs + [x for x in rows[rows.y == 1].province.unique() if x not in provs]))
    M = rows.pivot_table(index="province", columns="lab", values="p_cal_rf").reindex(index=provs, columns=cols)
    Yv = rows.pivot_table(index="province", columns="lab", values="y").reindex(index=provs, columns=cols)
    fig, ax = plt.subplots(figsize=(5.8, 0.22 * len(provs) + 1))
    im = ax.imshow(np.ma.masked_invalid(M.values), cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    for i in range(len(provs)):
        for j in range(len(cols)):
            if Yv.values[i, j] == 1:
                ax.add_patch(plt.Rectangle((j - .2, i - .3), .4, .6, fill=False, lw=1.3, ec="k"))
    ax.set_yticks(range(len(provs)))
    ax.set_yticklabels(provs, fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
    fig.colorbar(im).set_label("Probabilité recalibrée d'entrée en crise")
    fig.savefig(FIGURES / "fig13_probabilites.png")
    plt.close()

    # Figure 14 : carte choroplèthe des probabilités, provinces déjà en crise en gris hachuré
    last = pd.read_csv(REPORTS / "prevision_prospective.csv")
    vmax = max(.5, last.proba.max())
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    prob = dict(zip(last.province, last.proba))
    if POLY:
        sm = carte(ax, POLY, prob, "YlOrRd", 0, vmax, vide="#d9d9d9")
        pts = {pr: centre(r) for pr, r in POLY.items()}
        etiquettes(ax, pts, {r.province: f"{r.province} ({r.proba:.2f})".replace(".", ",") for _, r in last.head(6).iterrows()},
                   fs=6)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(fc="#d9d9d9", ec="#666666", lw=.35, label="Déjà en crise en mars 2024")],
                  loc="lower left", frameon=False, fontsize=6)
    else:
        for _, r in last.iterrows():
            x, y_ = XY[r.province]
            sm = ax.scatter(x, y_, s=40 + 300 * r.proba / max(last.proba.max(), .01), c=[r.proba], cmap="YlOrRd",
                            vmin=0, vmax=vmax, edgecolor="k", linewidth=.5)
    fig.colorbar(sm, ax=ax, fraction=.04, pad=.02, shrink=.8).set_label("Probabilité d'entrée en crise")
    fig.savefig(FIGURES / "fig14_prospectif.png")
    plt.close()
    print("figures :", sorted(f.name for f in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
