import pandas as pd
import pytest

from secal.config import PROCESSED


@pytest.fixture(scope="session")
def panel():
    if not (PROCESSED / "panel.csv").exists():
        pytest.skip("panel.csv absent : dvc pull ou dvc repro")
    return pd.read_csv(PROCESSED / "panel.csv")


@pytest.fixture(scope="session")
def table(panel):
    from secal.modeling import preparer
    return preparer(panel=panel)
