"""Fake training data and models for the tests, so they can run without the Understanding Society data.

Every value is drawn at random. Only the column names and code lists (the published Understanding Society
codes, e.g. ethnic group 1-17 and 97) follow adults_corrected.csv and children_non_imputed_middle_fidelity.parquet.
The records follow the rules the pipeline relies on:
    - households of each type have the right number of adults, and couples are reciprocal partners;
    - household attributes are the same for everyone in the household;
    - employment columns satisfy constraints.validate (employee, self-employed or not working);
    - minutes come in steps of 15 and incomes in steps of 10;
    - a+/c* households have total_children children in the children table.

train_fake_models() then runs the train_models.py sequence on them with 1 epoch and small random forests.
"""
import os
from contextlib import contextmanager

import numpy as np
import pandas as pd
import yaml

ADULTS_PER_TYPE = {"a0": 1, "a1+": 1, "c0": 2, "c1": 2, "c2": 2, "c3+": 2,
                   "m2": 2, "m3": 3, "m4": 4, "mc3": 3, "mc4": 4}
CHILDREN_PER_TYPE = {"a1+": (1, 2, 3), "c1": (1,), "c2": (2,), "c3+": (3, 4)}
COUPLE_TYPES = ("c0", "c1", "c2", "c3+", "mc3", "mc4")

ETHNIC_GROUPS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 97]
PARENT_EDUCATION = [1, 2, 3, 4, 5, 97]
QUALIFICATIONS = list(range(1, 16)) + [96]
NOT_WORKING_STATUS = [3, 4, 5, 6, 7, 8, 9, 10, 97]
GHQ = list("abcdefghijkl")
SF12 = {"sf_1": 5, "sf_2a": 3, "sf_2b": 3, "sf_3a": 5, "sf_3b": 5, "sf_4a": 5, "sf_4b": 5, "sf_5": 5,
        "sf_6a": 5, "sf_6b": 5, "sf_6c": 5, "sf_7": 5}

# column order of adults_corrected.csv
PERSON_CODES = ["category_person_ethnic_group", "category_person_father_education",
                "category_person_full_highest_qualification", "category_person_job_nssec", "category_person_job_sic",
                "category_person_job_status", "category_person_legal_marital_status",
                "category_person_mother_education", "hours_person_overtime", "hours_person_self_employment",
                "income_person_benefits", "income_person_investment", "income_person_miscellaneous",
                "income_person_pay", "income_person_pension", "income_person_second_job",
                "income_person_self_employment", "indicator_person_sex"]
VOCATIONAL = [f"indicator_person_vocational_qualification_{i}" for i in [1] + list(range(10, 16)) + list(range(2, 10))]
SCALES = (["ordinal_person_age", "ordinal_person_financial_situation"] + [f"ordinal_person_ghq_{q}" for q in GHQ]
          + ["ordinal_person_life_satisfaction"] + [f"ordinal_person_{s}" for s in SF12])
MLB = [f"mlb_{i}" for i in range(1, 38)]
COLUMNS = (["id_household", "id_partner", "id_person"] + PERSON_CODES + VOCATIONAL + SCALES
           + ["category_household_location", "total_children"] + MLB
           + ["indicator_person_is_employed", "indicator_person_is_self_employed", "category_household_type",
              "minutes_person_employment", "ordinal_household_total_cars", "category_household_house_ownership",
              "indicator_household_has_central_heating"])
INT_COLUMNS = [c for c in COLUMNS if c.startswith(("id_", "category_", "hours_", "ordinal_", "total_", "minutes_"))
               and c != "category_household_type"] + ["income_person_second_job"]
FLOAT_COLUMNS = [c for c in COLUMNS if c.startswith("income_") and c != "income_person_second_job"]
BOOL_COLUMNS = [c for c in COLUMNS if c.startswith(("indicator_", "mlb_"))]


def _steps(rng, step, low, high, size=None):
    """random multiples of step in [low, high]"""
    return rng.integers(low // step, high // step + 1, size) * step


def _employment(rng):
    """one adult's employment columns, valid under constraints.validate"""
    kind = rng.choice([0, 1, 2], p=[0.3, 0.2, 0.5])   # independent of age: every adult slot needs workers
    out = dict(indicator_person_is_employed=False, indicator_person_is_self_employed=False,
               minutes_person_employment=0, income_person_pay=0.0, hours_person_overtime=0,
               hours_person_self_employment=0, income_person_self_employment=0.0,
               category_person_job_nssec=0, category_person_job_sic=0,
               category_person_job_status=int(rng.choice(NOT_WORKING_STATUS)), income_person_second_job=0)
    if kind == 0:
        return out
    out.update(category_person_job_nssec=int(rng.integers(1, 36)), category_person_job_sic=int(rng.integers(1, 35)),
               income_person_second_job=int(_steps(rng, 10, 10, 500)) if rng.random() < 0.3 else 0)
    if kind == 1:   # self-employed: some make a loss
        out.update(indicator_person_is_self_employed=True, category_person_job_status=1,
                   hours_person_self_employment=int(rng.integers(1, 61)),
                   income_person_self_employment=float(_steps(rng, 10, -2000, 5000)))
    else:           # employee
        out.update(indicator_person_is_employed=True, category_person_job_status=2,
                   minutes_person_employment=int(_steps(rng, 15, 15, 3000)),
                   income_person_pay=float(_steps(rng, 10, 10, 5000)),
                   hours_person_overtime=int(rng.integers(1, 11)) if rng.random() < 0.6 else 0)
    return out


def _adult(rng, age, sex):
    row = {"ordinal_person_age": age, "indicator_person_sex": sex,
           "category_person_ethnic_group": int(rng.choice(ETHNIC_GROUPS)),
           "category_person_father_education": int(rng.choice(PARENT_EDUCATION)),
           "category_person_mother_education": int(rng.choice(PARENT_EDUCATION)),
           "category_person_full_highest_qualification": int(rng.choice(QUALIFICATIONS)),
           "category_person_legal_marital_status": int(rng.integers(1, 10)),
           "ordinal_person_financial_situation": int(rng.integers(1, 6)),
           "ordinal_person_life_satisfaction": int(rng.integers(1, 8))}
    for c in ("benefits", "investment", "miscellaneous", "pension"):
        row[f"income_person_{c}"] = float(_steps(rng, 10, 10, 2000)) if rng.random() < 0.3 else 0.0
    row.update({c: bool(rng.random() < 0.1) for c in VOCATIONAL})
    row.update({f"ordinal_person_ghq_{q}": int(rng.integers(1, 5)) for q in GHQ})
    row.update({f"ordinal_person_{s}": int(rng.integers(1, n + 1)) for s, n in SF12.items()})
    row.update({c: bool(rng.random() < 0.1) for c in MLB})
    row["mlb_37"] = False   # constant everywhere, so every household type has a dropout column
    row.update(_employment(rng))
    return row


def make_fake_data(households_per_type=40, seed=0):
    """(adults, children) with the columns and types of adults_corrected.csv and the children parquet"""
    rng = np.random.default_rng(seed)
    adults, children = [], []
    hh_id, person_id = 1000, 100000
    for htype, n_adults in ADULTS_PER_TYPE.items():
        for _ in range(households_per_type):
            hh_id += 1
            household = {"id_household": hh_id, "category_household_type": htype,
                         "category_household_location": int(rng.integers(1, 13)),
                         "ordinal_household_total_cars": int(rng.integers(0, 6)),
                         "category_household_house_ownership": int(rng.integers(1, 6)),
                         "indicator_household_has_central_heating": bool(rng.random() < 0.9),
                         "total_children": int(rng.choice(CHILDREN_PER_TYPE.get(htype, (0,))))}
            ids = list(range(person_id + 1, person_id + n_adults + 1))
            person_id += n_adults
            for i, pid in enumerate(ids):
                age = int(rng.integers(20, 60)) if htype in CHILDREN_PER_TYPE else int(rng.integers(16, 100))
                partner = None
                if htype in COUPLE_TYPES and i < 2:
                    partner = ids[1 - i]
                adults.append(household | _adult(rng, age, bool(i % 2 if partner else rng.random() < 0.5))
                              | {"id_person": pid, "id_partner": partner})
            for _ in range(household["total_children"]):
                person_id += 1
                children.append({"id_household": hh_id, "id_person": person_id,
                                 "indicator_person_sex": bool(rng.random() < 0.5),
                                 "ordinal_person_age": float(rng.integers(0, 16)),
                                 "category_person_ethnic_group": int(rng.choice(ETHNIC_GROUPS))})
    adults = pd.DataFrame(adults)[COLUMNS]
    adults[INT_COLUMNS] = adults[INT_COLUMNS].astype("int64[pyarrow]")
    adults[FLOAT_COLUMNS] = adults[FLOAT_COLUMNS].astype("double[pyarrow]")
    adults[BOOL_COLUMNS] = adults[BOOL_COLUMNS].astype("bool[pyarrow]")
    adults["category_household_type"] = adults["category_household_type"].astype("string[pyarrow]")
    children = pd.DataFrame(children).astype({"id_household": "uint64[pyarrow]", "id_person": "uint64[pyarrow]",
                                              "indicator_person_sex": "bool[pyarrow]",
                                              "category_person_ethnic_group": "int64[pyarrow]"})
    return adults, children


@contextmanager
def _small_forests(n_estimators=8):
    """the children models use 1024-tree forests (also in feature selection); 8 trees are enough for tests"""
    from sklearn.ensemble import RandomForestClassifier

    import synthwave.synthesizer.axolotl_tank as tank
    import synthwave.synthesizer.uk.generator as gen

    def small(**kwargs):
        return RandomForestClassifier(**(kwargs | {"n_estimators": n_estimators, "n_jobs": 1}))

    saved = gen.RandomForestClassifier, tank.RandomForestClassifier
    gen.RandomForestClassifier = tank.RandomForestClassifier = small
    try:
        yield
    finally:
        gen.RandomForestClassifier, tank.RandomForestClassifier = saved


def train_fake_models(out_dir, households_per_type=40, seed=0, epochs=1):
    """train_models.py on fake data. Writes adults.csv, model_<type>.pkl, dropouts_<type>.yaml and children/"""
    from synthwave.synthesizer.uk.generator import Syntets

    adults, children = make_fake_data(households_per_type, seed)
    os.makedirs(out_dir, exist_ok=True)
    children_dir = os.path.join(out_dir, "children")
    os.makedirs(children_dir, exist_ok=True)
    adults_csv = os.path.join(out_dir, "adults.csv")
    adults.to_csv(adults_csv, index=False)

    children = children.drop(columns=["id_person"])
    children[["ordinal_person_age", "category_person_ethnic_group"]] = (
        children[["ordinal_person_age", "category_person_ethnic_group"]].astype("uint8[pyarrow]"))

    syn = Syntets(adults, children_out_loc=children_dir)
    syn.split_data()
    syn.restructure_data()
    with _small_forests():
        syn.train_children(children)
    syn.drop_id_columns()
    syn.locate_degenerate_distributions()
    syn.convert_types()
    syn.init_models(_epochs=epochs, _batch_size=500)
    syn.attach_constraints()
    syn.train(save_path=out_dir + os.sep)
    with open(os.path.join(out_dir, "fake.yaml"), "w") as f:
        yaml.dump({"households_per_type": households_per_type, "seed": seed, "epochs": epochs}, f)
    return adults_csv, out_dir, children_dir
