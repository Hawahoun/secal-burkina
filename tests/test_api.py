"""API : santé et prévision (nécessite les modèles et rapports DVC)."""
import pytest

from secal.config import MODELS, REPORTS

pytestmark = pytest.mark.skipif(not ((MODELS / "rf.joblib").exists() and (REPORTS / "metrics.json").exists()),
                                reason="modèle ou rapports absents : dvc pull ou dvc repro")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api import app
    return TestClient(app)


def test_sante(client):
    r = client.get("/sante")
    assert r.status_code == 200
    assert r.json()["decision"] in {"GO", "NO-GO"}


def test_prevoir_valeurs_partielles(client):
    r = client.post("/prevoir", json={"part35": 0.12, "cycle_mars": 0, "violence_evenements_12m": 40})
    assert r.status_code == 200
    out = r.json()
    assert 0 <= out["probabilite_recalibree"] <= 1 and isinstance(out["alerte"], bool)
    assert out["alerte"] == (out["score"] >= out["seuil_score"])


def test_risque_croissant_avec_la_part35(client):
    bas = client.post("/prevoir", json={"part35": 0.0}).json()["score"]
    haut = client.post("/prevoir", json={"part35": 0.18, "part35_lag1": 0.15}).json()["score"]
    assert haut > bas


def test_validation_entree(client):
    assert client.post("/prevoir", json={"part35": 1.7}).status_code == 422


def test_champs_imputes_signales(client):
    out = client.post("/prevoir", json={"part35": 0.12, "cycle_mars": 1}).json()
    assert "var_prix_mil" in out["champs_imputes"] and "part35" not in out["champs_imputes"]


def test_province_deja_en_crise(client):
    out = client.post("/prevoir", json={"part35": 0.25, "cycle_mars": 1}).json()
    assert out["deja_en_crise"] is True and out["alerte"] is None and out["score"] is None


def test_cycle_courant_manquant(client):
    r = client.post("/prevoir", json={"cycle_mars": 1, "violence_evenements_12m": 10})
    assert r.status_code == 422 and "suspendue" in r.json()["detail"]


def test_provinces(client):
    r = client.get("/provinces")
    assert r.status_code == 200 and len(r.json()) > 0
