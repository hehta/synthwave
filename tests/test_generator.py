"""
Behaviour tests for Syntets.generator output structure.

Most tests sample from the real trained models (trained_v2/) and children models; they are
skipped when those files are not available. Run with:
    python -m pytest tests/test_generator.py -q
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import yaml

from synthwave.synthesizer import sdv_compat

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)

# 2026-11-30: SYNTH_MODEL_DIR as in generate_parallel.py; SDV 2 cannot load the SDV 1 models in trained_v2/v3
MODEL_DIR = os.environ.get("SYNTH_MODEL_DIR", "/storage/rfield/synthwave/trained_v2")
CHILDREN_DIR = "/storage/rfield/synthwave/trained_v2/children"
ADULTS_CSV = "/storage/rfield/synthwave/6jan26/adults_corrected.csv"
N_HOUSEHOLDS = 300

ALL_TYPES = ["a0", "a1+", "c0", "c1", "c2", "c3+", "m2", "m3", "m4", "mc3", "mc4"]
CHILD_TYPES = ["a1+", "c1", "c2", "c3+"]
MULTI_TYPES = {"m2": 2, "m3": 3, "m4": 4, "mc3": 3, "mc4": 4}

needs_models = pytest.mark.skipif(
    not (os.path.exists(MODEL_DIR) and os.path.exists(CHILDREN_DIR) and os.path.exists(ADULTS_CSV)),
    reason="trained models / data not available")


@pytest.fixture(scope="module")
def syn():
    from synthwave.synthesizer.uk.generator import Syntets
    adults = pd.read_csv(ADULTS_CSV, dtype_backend="pyarrow", nrows=1000)
    return Syntets(adults, children_out_loc=CHILDREN_DIR)


_cache = {}


def generate(syn, htype):
    """sample N_HOUSEHOLDS households of htype from the real model (cached per type)"""
    if htype not in _cache:
        model = sdv_compat.load_model(os.path.join(MODEL_DIR, f"model_{htype}.pkl"))
        with open(os.path.join(MODEL_DIR, f"dropouts_{htype}.yaml")) as f:
            dropouts = yaml.safe_load(f)
        df = syn.generator(_local_model=model, _household_type=htype, _local_dropouts=dropouts,
                           _mini_batch_id=0, _micro_batch_id=0, _total_rows=N_HOUSEHOLDS)
        _cache[htype] = (df, dropouts)
    return _cache[htype]


def is_child(df):
    return df["indicator_person_is_child"].astype(bool)


# ---------------------------------------------------------------- all types

@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_dropout_columns_filled_on_every_row(syn, htype):
    df, dropouts = generate(syn, htype)
    # dropout names carry _a<n> suffixes for wide-trained types; after stretching they lose them
    for col, value in dropouts.items():
        name = col if col in df.columns else re.sub(r"_a\d+$", "", col)
        adults = df[~is_child(df)] if "indicator_person_is_child" in df else df
        assert adults[name].notna().all(), f"{col} has nulls"


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_every_row_belongs_to_a_household(syn, htype):
    df, _ = generate(syn, htype)
    assert df["id_household"].notna().all()
    assert df["id_household"].nunique() == N_HOUSEHOLDS


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_output_is_one_row_per_person(syn, htype):
    df, _ = generate(syn, htype)
    wide = [c for c in df.columns if re.search(r"_[ac]\d+$", c)]
    assert wide == [], f"wide-format columns left in output: {wide[:5]}"


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_same_columns_as_single_adult_households(syn, htype):
    df, _ = generate(syn, htype)
    reference, _ = generate(syn, "a0")
    extra = set(df.columns) - set(reference.columns) - {"category_household_type", "total_children"}
    assert extra == set(), f"unexpected columns: {sorted(extra)}"


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_person_ids_unique(syn, htype):
    df, _ = generate(syn, htype)
    assert df["id_person"].notna().all()
    assert df["id_person"].is_unique


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_child_indicator_present(syn, htype):
    df, _ = generate(syn, htype)
    assert "indicator_person_is_child" in df.columns
    if htype not in CHILD_TYPES:
        assert not is_child(df).any()


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_schema_keeps_ids_and_total_children(syn, htype):
    from synthwave.synthesizer.uk.generator import Syntets
    df, _ = generate(syn, htype)
    schema = Syntets.generate_schema(df)
    for col in ["id_household", "id_person", "indicator_person_is_child"]:
        assert col in schema.names
    if "total_children" in df.columns:
        assert "total_children" in schema.names
    pa.Table.from_pandas(df=df, schema=schema, preserve_index=False)  # must convert cleanly


# ---------------------------------------------------------------- children

@needs_models
@pytest.mark.parametrize("htype", CHILD_TYPES)
def test_one_row_per_child_matching_total_children(syn, htype):
    df, _ = generate(syn, htype)
    children = df[is_child(df)].groupby("id_household").size()
    expected = df.groupby("id_household")["total_children"].first()
    children = children.reindex(expected.index, fill_value=0)
    assert (children == expected.astype(int)).all()


@needs_models
@pytest.mark.parametrize("htype", CHILD_TYPES)
def test_children_have_age_sex_ethnicity(syn, htype):
    df, _ = generate(syn, htype)
    kids = df[is_child(df)]
    for col in ["ordinal_person_age", "indicator_person_sex", "category_person_ethnic_group"]:
        assert kids[col].notna().all(), col


# ---------------------------------------------------------------- multi-adult households

@needs_models
@pytest.mark.parametrize("htype,n_adults", MULTI_TYPES.items())
def test_multi_adult_households_have_n_adult_rows(syn, htype, n_adults):
    df, _ = generate(syn, htype)
    sizes = df.groupby("id_household").size()
    assert (sizes == n_adults).all(), sizes.value_counts().to_dict()


@needs_models
@pytest.mark.parametrize("htype", ["mc3", "mc4"])
def test_couple_in_multi_adult_household_are_reciprocal_partners(syn, htype):
    df, _ = generate(syn, htype)
    for _, hh in df.groupby("id_household"):
        p0, p1 = hh.iloc[0], hh.iloc[1]
        assert p0["id_partner"] == p1["id_person"] and p1["id_partner"] == p0["id_person"]
        assert hh.iloc[2:]["id_partner"].isna().all()


# ---------------------------------------------------------------- couples trained wide (after retraining)

class _WideCoupleModel:
    """stands in for a CTGAN trained on wide couple data (the planned retraining)"""
    def sample(self, num_rows, batch_size=None):
        rng = np.random.default_rng(0)
        return pd.DataFrame({
            "ordinal_person_age_a0": rng.integers(40, 80, num_rows),
            "ordinal_person_age_a1": rng.integers(18, 40, num_rows),
            "indicator_person_sex_a0": rng.integers(0, 2, num_rows).astype(bool),
            "indicator_person_sex_a1": rng.integers(0, 2, num_rows).astype(bool),
            "category_household_location": rng.integers(1, 13, num_rows),
        })


@needs_models
def test_wide_trained_c0_gives_two_reciprocal_partners_per_household(syn):
    df = syn.generator(_local_model=_WideCoupleModel(), _household_type="c0", _local_dropouts={},
                       _mini_batch_id=0, _micro_batch_id=0, _total_rows=50)
    assert len(df) == 100
    assert (df.groupby("id_household").size() == 2).all()
    assert df["id_person"].is_unique
    for _, hh in df.groupby("id_household"):
        assert set(hh["id_partner"]) == set(hh["id_person"])


# ---------------------------------------------------------------- raw samples from the retrained models

EMPLOYMENT_COLUMNS = ["indicator_person_is_self_employed", "indicator_person_is_employed",
                      "minutes_person_employment", "income_person_pay", "hours_person_overtime",
                      "hours_person_self_employment", "income_person_self_employment",
                      "category_person_job_nssec", "category_person_job_sic", "category_person_job_status",
                      "income_person_second_job"]
_raw = {}


def raw_sample(htype):
    if htype not in _raw:
        _raw[htype] = sdv_compat.frame(
            sdv_compat.load_model(os.path.join(MODEL_DIR, f"model_{htype}.pkl")).sample(N_HOUSEHOLDS))
    return _raw[htype]


def adult_suffixes(df):
    return sorted({c[-3:] for c in df.columns if re.match(r"ordinal_person_age_a\d$", c)}) or [""]


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_model_samples_satisfy_employment_rules(htype):
    from synthwave.synthesizer.uk.constraints import validate
    s = raw_sample(htype)
    for suf in adult_suffixes(s):
        cols = [c + suf for c in EMPLOYMENT_COLUMNS if c + suf in s.columns]
        has_second_job = len(cols) == len(EMPLOYMENT_COLUMNS)
        assert validate(cols, s, has_second_job).all(), f"adult {suf or 'a0'}"


@needs_models
@pytest.mark.parametrize("htype", [t for t in ALL_TYPES if t.startswith(("c", "m"))])
def test_model_samples_keep_adults_in_age_order(htype):
    s = raw_sample(htype)
    ages = [f"ordinal_person_age{suf}" for suf in adult_suffixes(s)]
    assert len(ages) >= 2, "multi-adult model not trained wide"
    assert (s[ages[0]] >= s[ages[1]]).all()
    if htype in ("m3", "m4"):
        assert all((s[ages[i]] >= s[ages[i + 1]]).all() for i in range(len(ages) - 1))


@needs_models
@pytest.mark.parametrize("htype", ALL_TYPES)
def test_most_raw_draws_survive_the_constraints(htype):
    """the job-code repair keeps reject sampling cheap (it used to keep 0.1-3.5% of draws for multi-adult types)"""
    m = sdv_compat.load_model(os.path.join(MODEL_DIR, f"model_{htype}.pkl"))
    m._set_random_state(0)
    np.random.seed(0)
    s = m._data_processor.reverse_transform(m._sample(2000))
    if hasattr(m._data_processor, "filter_valid"):   # SDV 1
        kept = len(m._data_processor.filter_valid(m.reverse_transform_constraints(s))) / 2000
    else:   # SDV 2 (2026-11-30): reverse_transform_constraints drops the invalid rows itself
        kept = len(sdv_compat.frame(m.reverse_transform_constraints(sdv_compat.tables(m, sdv_compat.frame(s))))) / 2000
    assert kept >= 0.5, f"only {kept:.1%} of raw draws are valid"


# ---------------------------------------------------------------- negative values

def test_mask_impossible_negatives_keeps_self_employment_losses():
    from synthwave.synthesizer.uk.generator import Syntets
    df = pd.DataFrame({"income_person_self_employment": [-500, 0, 800],
                       "income_person_pay": [-10, 0, 100],
                       "ordinal_person_age": [30, 40, 50]})
    out = Syntets.mask_impossible_negatives(df)
    assert out["income_person_self_employment"].tolist() == [-500, 0, 800]
    assert np.isnan(out.loc[0, "income_person_pay"]) and out.loc[2, "income_person_pay"] == 100
    assert out["ordinal_person_age"].tolist() == [30, 40, 50]


@needs_models
@pytest.mark.parametrize("htype", ["m3", "mc4"])
def test_self_employment_losses_survive_to_parquet(syn, htype):
    from synthwave.synthesizer.uk.generator import Syntets
    df, _ = generate(syn, htype)
    df = Syntets.mask_impossible_negatives(df.copy())
    se = df["indicator_person_is_self_employed"].astype(bool)
    assert (df.loc[se, "income_person_self_employment"] < 0).any(), "no self-employment losses left"
    table = pa.Table.from_pandas(df=df, schema=Syntets.generate_schema(df), preserve_index=False)
    assert pa.compute.min(table["income_person_self_employment"]).as_py() < 0


# ---------------------------------------------------------------- exact household count

class _ShortModel(_WideCoupleModel):
    """like SDV reject sampling when it runs out of tries: the first call returns one row fewer than asked"""
    def __init__(self):
        self.calls = []

    def sample(self, num_rows, batch_size=None):
        self.calls.append(num_rows)
        return super().sample(num_rows - 1 if len(self.calls) == 1 else num_rows, batch_size)


@needs_models
def test_generator_tops_up_when_the_model_returns_too_few_households(syn):
    model = _ShortModel()
    df = syn.generator(_local_model=model, _household_type="c0", _local_dropouts={},
                       _mini_batch_id=0, _micro_batch_id=0, _total_rows=50)
    assert df["id_household"].nunique() == 50
    assert len(df) == 100
    assert model.calls == [50, 1]
