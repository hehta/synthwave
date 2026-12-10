"""
Behaviour tests for the Syntets training pipeline (restructure_data, attach_constraints, fit).

Uses a small real subset of adults_corrected.csv (a few households per type) and 1 training epoch.
Skipped when the data is not available. Run with:
    python -m pytest tests/test_training.py -q
"""
import os
import warnings

import pandas as pd
import pytest

from synthwave.synthesizer import sdv_compat

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)

ADULTS_CSV = "/storage/rfield/synthwave/6jan26/adults_corrected.csv"
HOUSEHOLDS_PER_TYPE = 40
N_SAMPLE = 300

COUPLE_TYPES = ["c0", "c1", "c2", "c3+"]
ADULTS_PER_TYPE = {"a0": 1, "a1+": 1, "c0": 2, "c1": 2, "c2": 2, "c3+": 2,
                   "m2": 2, "m3": 3, "m4": 4, "mc3": 3, "mc4": 4}
EMPLOYMENT_COLUMNS = ["indicator_person_is_self_employed", "indicator_person_is_employed",
                      "minutes_person_employment", "income_person_pay", "hours_person_overtime",
                      "hours_person_self_employment", "income_person_self_employment",
                      "category_person_job_nssec", "category_person_job_sic", "category_person_job_status",
                      "income_person_second_job"]

pytestmark = pytest.mark.skipif(not os.path.exists(ADULTS_CSV), reason="training data not available")


@pytest.fixture(scope="module")
def adults_subset():
    adults = pd.read_csv(ADULTS_CSV, dtype_backend="pyarrow", engine="pyarrow")
    keep = (adults[["category_household_type", "id_household"]].drop_duplicates()
            .groupby("category_household_type").head(HOUSEHOLDS_PER_TYPE)["id_household"])
    return adults[adults["id_household"].isin(keep)].reset_index(drop=True)


@pytest.fixture(scope="module")
def restructured(adults_subset):
    from synthwave.synthesizer.uk.generator import Syntets
    syn = Syntets(adults_subset)
    syn.split_data()
    syn.restructure_data()
    return syn


@pytest.fixture(scope="module")
def fitted(restructured):
    """the train_models.py sequence (minus children), 1 epoch"""
    syn = restructured
    syn.drop_id_columns()
    syn.locate_degenerate_distributions()
    syn.convert_types()
    syn.init_models(_epochs=1, _batch_size=500)
    syn.attach_constraints()
    for g in syn.subsets:
        syn.groups[g]["model"].fit(sdv_compat.tables(syn.groups[g]["model"], syn.groups[g]["data"]))
    return syn


def adult_suffixes(df):
    s = sorted({c[-3:] for c in df.columns if c.startswith("ordinal_person_age_a")})
    return s or [""]


# ---------------------------------------------------------------- restructure_data

@pytest.mark.parametrize("htype", COUPLE_TYPES)
def test_couples_restructured_to_one_row_per_household(restructured, htype):
    df = restructured.groups[htype]["data"]
    assert "ordinal_person_age_a0" in df.columns and "ordinal_person_age_a1" in df.columns
    assert "ordinal_person_age" not in df.columns
    assert "ordinal_person_age_a2" not in df.columns


@pytest.mark.parametrize("htype", COUPLE_TYPES)
def test_couples_older_partner_first(restructured, htype):
    df = restructured.groups[htype]["data"]
    assert (df["ordinal_person_age_a0"] >= df["ordinal_person_age_a1"]).all()


@pytest.mark.parametrize("htype", COUPLE_TYPES)
def test_couples_no_missing_partner(restructured, htype):
    df = restructured.groups[htype]["data"]
    person_cols = [c for c in df.columns if c.endswith(("_a0", "_a1"))]
    assert df[person_cols].notna().all().all()


# ---------------------------------------------------------------- attach_constraints

@pytest.mark.parametrize("htype", ADULTS_PER_TYPE)
def test_employment_constraint_attached_for_every_adult(fitted, htype):
    names = [type(c).__name__ for c in fitted.groups[htype]["model"].get_constraints()]
    assert names.count("EmploymentConstraint") == ADULTS_PER_TYPE[htype], names


@pytest.mark.parametrize("htype", [t for t, n in ADULTS_PER_TYPE.items() if n > 1])
def test_age_order_and_couple_constraints_attached(fitted, htype):
    names = [type(c).__name__ for c in fitted.groups[htype]["model"].get_constraints()]
    assert "Inequality" in names, names
    if htype.startswith("c") or htype.startswith("mc"):
        assert "FixedCombinations" in names, names


# ---------------------------------------------------------------- samples from a fitted model

@pytest.mark.parametrize("htype", ADULTS_PER_TYPE)
def test_samples_satisfy_employment_rules(fitted, htype):
    from synthwave.synthesizer.uk.constraints import validate
    s = sdv_compat.frame(fitted.groups[htype]["model"].sample(N_SAMPLE))
    for suf in adult_suffixes(s):
        cols = [c + suf for c in EMPLOYMENT_COLUMNS]
        has_second_job = cols[-1] in s.columns
        cols = cols if has_second_job else cols[:-1]
        assert validate(cols, s, has_second_job).all(), f"adult {suf or 'a0'}"


@pytest.mark.parametrize("htype", [t for t, n in ADULTS_PER_TYPE.items() if n > 1])
def test_samples_keep_adults_in_age_order(fitted, htype):
    s = sdv_compat.frame(fitted.groups[htype]["model"].sample(N_SAMPLE))
    ages = [f"ordinal_person_age{suf}" for suf in adult_suffixes(s)]
    assert (s[ages[0]] >= s[ages[1]]).all()
    if htype in ("m3", "m4"):
        assert all((s[ages[i]] >= s[ages[i + 1]]).all() for i in range(len(ages) - 1))


@pytest.mark.parametrize("htype", ["a0", "c0", "mc3"])
def test_samples_respect_fixed_increments(fitted, htype):
    s = sdv_compat.frame(fitted.groups[htype]["model"].sample(N_SAMPLE))
    for c in s.columns:
        if c.startswith("minutes_"):
            assert (s[c] % 15 == 0).all(), c
        if c.startswith("income_"):
            assert (s[c] % 10 == 0).all(), c


# ---------------------------------------------------------------- transformers (2026-11-29)
# SDV's add_constraints() builds a new data processor without CTGAN's defaults ({'categorical': None,
# 'boolean': None}: leave them to CTGAN, which one-hot encodes them and trains on them as discrete columns). So
# every categorical and boolean column got a UniformEncoder and CTGAN modelled them as continuous: the trained_v2
# models drew job status almost independently of the employment flags and gave too few self-employed (a1+: 1.6%,
# training 4.7%).

@pytest.fixture(scope="module")
def constrained(adults_subset):
    from synthwave.synthesizer.uk.generator import Syntets
    syn = Syntets(adults_subset[adults_subset["category_household_type"].isin(["a1+", "c0"])])
    syn.split_data()
    syn.restructure_data()
    syn.drop_id_columns()
    syn.locate_degenerate_distributions()
    syn.convert_types()
    syn.init_models(_epochs=1, _batch_size=500)
    syn.attach_constraints()
    return syn


@pytest.mark.parametrize("htype", ["a1+", "c0"])
def test_categorical_and_boolean_columns_are_left_to_ctgan(constrained, htype):
    model = constrained.groups[htype]["model"]
    sdtypes = {c: m["sdtype"] for c, m in model.get_metadata().to_dict()["tables"][htype]["columns"].items()}
    transformers = model.get_transformers()
    discrete = [c for c, s in sdtypes.items() if s in ("categorical", "boolean") and c in transformers]
    assert discrete
    wrong = {c: type(transformers[c]).__name__ for c in discrete if transformers[c] is not None}
    assert not wrong, wrong


@pytest.mark.parametrize("htype", ["a1+"])
def test_numerical_columns_keep_float_formatter(constrained, htype):
    from rdt.transformers import FloatFormatter
    t = constrained.groups[htype]["model"].get_transformers()
    assert isinstance(t["ordinal_person_age"], FloatFormatter)


# 2026-11-30: SDV 2 has no computer_representation in the metadata, so the integer types metadata_constructor picks
# from the data (UInt8 for ages etc.) must still reach the numerical transformers, or the models give fractions.
@pytest.mark.parametrize("htype", ["a1+", "c0"])
def test_numerical_columns_keep_integer_representation(constrained, htype):
    from synthwave.synthesizer.utils import numerical_representations
    data = constrained.groups[htype]["data"]
    expected = numerical_representations(data)
    ages = [c for c in expected if c.startswith("ordinal_person_age")]   # one per adult in multi-adult types
    assert ages and all(expected[c] == "UInt8" for c in ages)
    t = constrained.groups[htype]["model"].get_transformers()
    got = {c: t[c].computer_representation for c in expected if c in t and t[c] is not None}
    assert got
    wrong = {c: (got[c], expected[c]) for c in got if got[c] != expected[c]}
    assert not wrong, wrong
