"""Tests for flatten_for_cleaning.py / fix_nof_parent.py: the bridge between the generator's hive output and
cleanSyntheticData.R, now covering all 11 household types."""
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import flatten_for_cleaning as ffc  # noqa: E402
import fix_nof_parent as fnp  # noqa: E402


def _people(htype, n_adults, n_children=0, hh=1):
    """One household of the given type, laid out as the generator writes it (household columns padded onto
    children, children with job status 3 and zeros)."""
    rows = []
    for i in range(n_adults + n_children):
        child = i >= n_adults
        rows.append({
            "id_household": hh, "id_person": hh * 100 + i, "id_partner": None,
            "indicator_person_is_child": child,
            "ordinal_person_age": 5 if child else 40 + i,
            "indicator_person_sex": bool(i % 2),
            "category_person_ethnic_group": 1,
            "category_person_job_status": 3 if child else 1,
            "category_person_full_highest_qualification": 96 if child else 4,
            "minutes_person_employment": 0 if child else 600,
            "income_person_pay": 0 if child else 900,
            "ordinal_household_total_cars": 1,
            "category_household_house_ownership": 2,
            "category_household_location": 7,
            "indicator_household_has_central_heating": "true",
        })
    tb = pa.Table.from_pylist(rows)
    if n_children:  # the generator only writes these two for child-bearing types
        tb = tb.append_column("total_children", pa.array([n_children] * tb.num_rows, pa.uint8()))
        tb = tb.append_column("category_household_type",
                              pa.array([ffc.HOUSEHOLD_ID_MAP[htype]] * tb.num_rows, pa.uint8()))
    return tb


def test_household_id_map_matches_generator():
    src = open(os.path.join(os.path.dirname(__file__), "..", "src", "synthwave", "synthesizer", "uk",
                            "generator.py")).read()
    for t, i in ffc.HOUSEHOLD_ID_MAP.items():
        assert f'"{t}"' in src
    assert list(ffc.HOUSEHOLD_ID_MAP) == ["a0", "a1+", "c0", "c1", "c2", "c3+", "m2", "m3", "mc3", "m4", "mc4"]


def test_every_type_goes_in_exactly_one_slot():
    assert set(ffc.SINGLE_TYPES) | set(ffc.COUPLE_TYPES) == set(ffc.HOUSEHOLD_ID_MAP)
    assert not set(ffc.SINGLE_TYPES) & set(ffc.COUPLE_TYPES)
    assert set(ffc.SINGLE_TYPES) == {"a0", "a1+"}


def test_children_have_only_age_sex_ethnicity_and_ids():
    out = ffc.transform(_people("c1", 2, 1), "_a", "c1").to_pylist()
    child = out[2]
    kept = {k for k, v in child.items() if v is not None}
    assert kept == {"id_household_a", "id_person_a", "ordinal_age_a", "indicator_sex_a",
                    "category_ethnic_group_a"}
    # so cleanSyntheticData.R, which flags children by a missing category_location, finds them
    assert child["category_location_a"] is None


def test_adults_keep_their_values():
    adult = ffc.transform(_people("c1", 2, 1), "_a", "c1").to_pylist()[0]
    assert adult["category_location_a"] == 7
    assert adult["income_pay_a"] == 900
    assert adult["hours_week_e_a"] == 10.0
    assert adult["total_children_a"] == 1


def test_household_type_and_total_children_are_added_to_types_without_them():
    for htype in ("a0", "c0", "m3", "mc4"):
        out = ffc.transform(_people(htype, 2), "_a", htype).to_pylist()
        assert {r["category_household_type_a"] for r in out} == {ffc.HOUSEHOLD_ID_MAP[htype]}
        assert {r["total_children_a"] for r in out} == {0}


def test_the_generators_child_flag_is_dropped():
    # R derives indicator_is_child itself; passing ours through gave a stray indicator_is_is_child column
    names = ffc.transform(_people("c1", 2, 1), "_a", "c1").column_names
    assert not [n for n in names if "is_child" in n]


def test_all_types_end_up_with_the_same_columns():
    names = {t: set(ffc.transform(_people(t, 2, 1 if t in ("a1+", "c1", "c2", "c3+") else 0), "_a", t)
                    .column_names) for t in ffc.HOUSEHOLD_ID_MAP}
    assert len({frozenset(v) for v in names.values()}) == 1


def test_household_attrs_are_the_R_names_of_the_household_columns():
    # these are the names cleanSyntheticData.R uses after fnFixColumnNames (indicator_ -> indicator_is_)
    assert set(ffc.household_attrs()) == {"category_location", "ordinal_total_cars", "category_house_ownership",
                                          "indicator_is_central_heating", "category_household_type",
                                          "total_children"}


def test_household_attrs_exist_in_transformed_columns():
    names = {n[:-len("_a")] for n in ffc.transform(_people("c1", 2, 1), "_a", "c1").column_names}
    r_names = {("indicator_is_" + n[len("indicator_"):]) if n.startswith("indicator_") else n for n in names}
    assert set(ffc.household_attrs()) <= r_names


def _hive(root, htype, minb, micb, tb):
    d = os.path.join(root, "category_household_location=7")
    os.makedirs(d, exist_ok=True)
    pq.write_table(tb.drop(["category_household_location"]),
                   os.path.join(d, f"part-{htype}-{minb}-{micb}-0.parquet"))


def test_main_writes_one_pair_per_mini_batch_with_all_types(tmp_path, monkeypatch):
    root, out = tmp_path / "synth", tmp_path / "toClean"
    hh = 0
    for minb in (0, 1):
        for micb in (0, 1):
            for t in ffc.HOUSEHOLD_ID_MAP:
                hh += 1
                kids = 1 if t in ("a1+", "c1", "c2", "c3+") else 0
                _hive(str(root), t, minb, micb, _people(t, 1 if t.startswith("a") else 2, kids, hh=hh))
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(out)])
    ffc.main()
    assert sorted(os.listdir(out)) == ["cl1", "cl2", "sp1", "sp2"]
    single = pq.read_table(out / "sp1" / "single_1.parquet")
    couple = pq.read_table(out / "cl1" / "couple_1.parquet")
    assert sorted(set(single["category_household_type_a0"].drop_null().to_pylist())) == [0, 1]
    assert sorted(set(couple["category_household_type_a"].drop_null().to_pylist())) == list(range(2, 11))
    assert single.num_rows == 2 * (1 + 2)       # a0: 1 adult, a1+: 1 adult + 1 child; 2 micro-batches
    assert {n[:-3] for n in single.column_names} == {n[:-2] for n in couple.column_names}


def test_main_splits_each_mini_batch_into_pairs(tmp_path, monkeypatch):
    root, out = tmp_path / "synth", tmp_path / "toClean"
    hh = 0
    for micb in range(4):
        for t in ffc.HOUSEHOLD_ID_MAP:
            hh += 1
            _hive(str(root), t, 0, micb, _people(t, 2, 1 if t in ("a1+", "c1", "c2", "c3+") else 0, hh=hh))
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(out), "--splits", "2"])
    ffc.main()
    assert sorted(os.listdir(out / "sp1")) == ["single_1.1.parquet", "single_1.2.parquet"]
    assert sorted(os.listdir(out / "cl1")) == ["couple_1.1.parquet", "couple_1.2.parquet"]
    # every file holds every type, so each one is a complete sample for the cohort construction
    for k in (1, 2):
        table = pq.read_table(out / "cl1" / f"couple_1.{k}.parquet")
        types = set(table["category_household_type_a"].drop_null().to_pylist())
        assert types == set(range(2, 11))


def test_main_refuses_a_missing_type(tmp_path, monkeypatch):
    root, out = tmp_path / "synth", tmp_path / "toClean"
    for t in [t for t in ffc.HOUSEHOLD_ID_MAP if t != "m4"]:
        _hive(str(root), t, 0, 0, _people(t, 2))
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--out", str(out)])
    with pytest.raises(SystemExit, match="m4"):
        ffc.main()


@pytest.mark.parametrize("htype,expected", [("a0", 1), ("a1+", 1), ("c0", 2), ("c3+", 2), ("mc3", 2),
                                            ("mc4", 2), ("m2", 0), ("m3", 0), ("m4", 0)])
def test_fix_nof_parent(tmp_path, htype, expected):
    f = tmp_path / "combined_cleaned_single1_couple1.parquet"
    # R sets 1 for everything in the single slot and 2 for everything in the couple slot
    pq.write_table(pa.table({"category_household_type": pa.array([ffc.HOUSEHOLD_ID_MAP[htype]] * 3, pa.float64()),
                             "nof_parent": pa.array([1.0 if htype.startswith("a") else 2.0] * 3),
                             "id_household": ["1", "1", "1"]}), f)
    fnp.fix_file(str(f))
    tb = pq.read_table(f)
    assert tb["nof_parent"].to_pylist() == [expected] * 3
    assert tb.column_names == ["category_household_type", "nof_parent", "id_household"]


# ---- highest qualification (hiqual_dv) for the cohort scripts' mapSynthVariable.csv ---------------------------------

def _map_qualification(monkeypatch):
    """The repo's row-wise reference implementation (it reads a yaml by a path relative to its own directory)."""
    import importlib
    here = os.path.join(os.path.dirname(__file__), "..", "src", "synthwave", "utils", "uk")
    monkeypatch.chdir(here)
    return importlib.import_module("synthwave.utils.uk.alignment_census").map_qualification


def test_highest_qualification_matches_map_qualification(monkeypatch):
    import numpy as np
    import pandas as pd
    ref = _map_qualification(monkeypatch)
    rng = np.random.default_rng(0)
    n = 20_000
    fq = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 96], n)
    vq = {i: rng.random(n) < (0.5 if i in (5, 8, 9, 11) else 0.08) for i in range(1, 16)}
    vq_none = rng.random(n) < 0.3  # plenty of rows with no vocational qualification at all
    for i in vq:
        vq[i] &= ~vq_none
    df = pd.DataFrame({"category_person_full_highest_qualification": fq,
                       **{f"indicator_person_vocational_qualification_{i}": vq[i] for i in vq}})
    expected = df.apply(ref, axis=1).astype("Int64").tolist()
    got = ffc.highest_qualification(pa.Table.from_pandas(df)).to_pylist()
    assert got == expected


def test_transform_adds_highest_qualification_for_adults_only():
    tb = _people("c1", 2, 1)
    for i in range(1, 16):
        tb = tb.append_column(f"indicator_person_vocational_qualification_{i}", pa.array([False] * tb.num_rows))
    out = ffc.transform(tb, "_a", "c1").to_pylist()
    assert [r["category_highest_qualification_a"] for r in out] == [2, 2, None]  # qfhigh 4 -> 2 other higher degree
