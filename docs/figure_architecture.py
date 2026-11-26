"""Figure 1 du mémoire (python docs/figure_architecture.py) : architecture du pipeline secal-burkina v1.2 (six étapes DVC)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

for f in fm.findSystemFonts():
    if "Inter" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Inter"

W, H = 1271, 767
fig = plt.figure(figsize=(W / 220, H / 220), dpi=220)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
BLUE = ("#eef5fb", "#2a6b86")
ORANGE = ("#fff4e6", "#e07b39")
GREEN = ("#e8f6f1", "#2a9d8f")


def box(x, y, w, h, text, col, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", fc=col[0], ec=col[1], lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#222", linespacing=1.35)
    return (x, y, w, h)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.1, mutation_scale=9))


ax.text(W / 2, 32, "Sources ouvertes (plateforme HDX) — data/raw versionné par DVC", ha="center", va="center",
        fontsize=7.8, color="#2a6b86", fontweight="bold")
src = ["Cadre Harmonisé\nphases (cible)", "CHIRPS\npluie", "NDVI\nvégétation", "PAM\nprix (64 marchés)", "ACLED\nconflits"]
for k, s in enumerate(src):
    x = 30 + k * 245
    box(x, 64, 218, 92, s, BLUE)
    arrow(x + 109, 156, 635, 222)
box(350, 224, 572, 86, "ingest : nettoyage, normalisation des noms,\nappariement aux 45 provinces → data/interim", ORANGE)
arrow(636, 310, 636, 352)
box(323, 354, 626, 86, "build_panel : agrégation des sous-zones, cible au cycle suivant,\n"
                       "variables antérieures à la date d'analyse → panel.csv", ORANGE)
arrow(636, 440, 636, 482)
box(323, 484, 626, 86, "train : logit, forêt aléatoire, XGBoost ; validation imbriquée,\n"
                       "seuil de Sarlin, recalibrage de Platt → models/", ORANGE)
box(20, 628, 300, 86, "evaluate : métriques, bootstrap,\ntests H1-H3, SHAP, GO / NO-GO", ORANGE, fs=6.1)
box(338, 628, 130, 86, "figures", ORANGE, fs=6.1)
box(486, 628, 205, 86, "robustesse :\n10 variantes", ORANGE, fs=6.1)
box(712, 628, 208, 86, "models/\nMODEL_CARD.md", GREEN, fs=6.1)
box(940, 628, 312, 86, "Services : API FastAPI,\ntableau de bord Streamlit, Docker", GREEN, fs=6.1)
arrow(600, 570, 170, 626)
arrow(630, 570, 588, 626)
arrow(660, 570, 800, 626)
arrow(320, 671, 336, 671)
arrow(920, 671, 938, 671)
ax.text(34, 390, "Git / GitHub :\ncode, params.yaml,\ndvc.lock, étiquettes ;\nCI GitHub Actions", fontsize=5.7, style="italic",
        color="#555", va="center", linespacing=1.4)
ax.text(1237, 390, "dvc.yaml : six étapes déclarant\nleurs dépendances, paramètres\net sorties ; dvc repro ne\nrelance que ce qui a changé",
        fontsize=5.7, style="italic", color="#555", va="center", ha="right", linespacing=1.4)
fig.savefig("docs/architecture.png", dpi=220)
