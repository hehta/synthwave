"""Shared fixtures: trained models and training data, real or fake.

By default the tests train small models on fake data (tests/fake_data.py, about a minute), so they run anywhere,
including GitHub Actions. To test real models / data instead, set:
    SYNTH_MODEL_DIR     directory with model_<type>.pkl and dropouts_<type>.yaml
    SYNTH_CHILDREN_DIR  children models (default: $SYNTH_MODEL_DIR/children)
    SYNTH_ADULTS_CSV    adults_corrected.csv (also used by test_training.py)
"""
import os
from types import SimpleNamespace

import pytest

from fake_data import make_fake_data, train_fake_models


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """paths to the models, the children models and the adults csv they were trained on"""
    model_dir = os.environ.get("SYNTH_MODEL_DIR")
    if model_dir:
        children_dir = os.environ.get("SYNTH_CHILDREN_DIR", os.path.join(model_dir, "children"))
        adults_csv = os.environ.get("SYNTH_ADULTS_CSV")
        if not adults_csv:
            pytest.fail("SYNTH_MODEL_DIR is set, so set SYNTH_ADULTS_CSV too")
        return SimpleNamespace(model_dir=model_dir, children_dir=children_dir, adults_csv=adults_csv, fake=False)
    adults_csv, model_dir, children_dir = train_fake_models(str(tmp_path_factory.mktemp("fake_models")))
    return SimpleNamespace(model_dir=model_dir, children_dir=children_dir, adults_csv=adults_csv, fake=True)


@pytest.fixture(scope="session")
def adults_data():
    """the adults training data: SYNTH_ADULTS_CSV if set, otherwise fake"""
    import pandas as pd

    adults_csv = os.environ.get("SYNTH_ADULTS_CSV")
    if adults_csv:
        return pd.read_csv(adults_csv, dtype_backend="pyarrow", engine="pyarrow")
    return make_fake_data()[0]
