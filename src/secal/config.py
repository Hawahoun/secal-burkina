"""Chemins du dépôt et lecture de params.yaml."""
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("SECAL_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


@lru_cache(maxsize=1)
def params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def features(p: dict | None = None) -> list[str]:
    """Liste ordonnée des variables explicatives selon params.yaml."""
    p = p or params()
    v = p["variables"]
    out = list(v["etat"]) + list(v["climat"]) + list(v["marches"]) + list(v["securite"])
    if v.get("cycle", True):
        out.append("cycle_mars")
    return out


def norm(s: str) -> str:
    """Nom normalisé (sans accents, minuscules, lettres seules) pour apparier les sources."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def ensure_dirs() -> None:
    for d in (INTERIM, PROCESSED, MODELS, REPORTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
