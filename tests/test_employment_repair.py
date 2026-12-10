"""
Tests for the job-code repair in EmploymentConstraint.reverse_transform
(see docs/employment_job_code_repair.md).

Run with:
    python -m pytest tests/test_employment_repair.py -q
"""
import numpy as np
import pandas as pd
import pytest

from synthwave.synthesizer.uk.constraints import (EmploymentConstraint, TARGET_ORDER, assign_work_kind,
                                                  learn_work_kind, validate)

COLS = [c + "_a0" for c, _ in TARGET_ORDER]
SE, E, MIN, PAY, OT, SEH, SEI, NSSEC, SIC, STATUS, SECOND = COLS


def person(se, e, nssec, sic, status, minutes=0, pay=0, seh=0, sei=0, second=0):
    return {SE: se, E: e, MIN: minutes, PAY: pay, OT: 0, SEH: seh, SEI: sei,
            NSSEC: nssec, SIC: sic, STATUS: status, SECOND: second}


# donors: valid people of each kind, so the repair has codes to draw from
DONORS = [
    person(False, True, 7, 27, 2, minutes=2400, pay=1500),   # employee
    person(False, True, 15, 32, 2, minutes=1800, pay=900),   # employee
    person(True, False, 14, 18, 1, seh=40, sei=800),         # self-employed
    person(False, False, 0, 0, 4),                           # retired
    person(False, False, 0, 0, 7),                           # student
]


def run(rows, seed=0):
    df = pd.DataFrame(rows + DONORS)
    np.random.seed(seed)
    out = EmploymentConstraint(COLS).reverse_transform(df.copy())
    return df, out


def test_not_working_with_job_codes_gets_codes_cleared():
    _, out = run([person(False, False, 7, 27, 4)])
    assert out.loc[0, [NSSEC, SIC]].tolist() == [0, 0]
    assert out.loc[0, STATUS] == 4  # a valid non-working status is kept


@pytest.mark.parametrize("status", [1, 2])
def test_not_working_with_working_status_gets_a_non_working_status(status):
    _, out = run([person(False, False, 0, 0, status)])
    assert out.loc[0, STATUS] not in (1, 2)
    assert out.loc[0, STATUS] in (4, 7)  # drawn from the non-working people in the batch


def test_employee_without_job_codes_gets_codes_from_an_employee():
    _, out = run([person(False, True, 0, 0, 2, minutes=2400, pay=1500)])
    donor_codes = {(7, 27), (15, 32)}
    assert (out.loc[0, NSSEC], out.loc[0, SIC]) in donor_codes


def test_self_employed_without_job_codes_gets_codes_from_a_self_employed_person():
    _, out = run([person(True, False, 0, 0, 1, seh=30, sei=500)])
    assert (out.loc[0, NSSEC], out.loc[0, SIC]) == (14, 18)


def test_employee_with_self_employed_status_gets_an_employee_status():
    _, out = run([person(False, True, 7, 27, 1, minutes=2400, pay=1500)])
    assert out.loc[0, STATUS] == 2


def test_self_employed_with_employee_status_gets_a_self_employed_status():
    _, out = run([person(True, False, 14, 18, 2, seh=30, sei=500)])
    assert out.loc[0, STATUS] == 1


@pytest.mark.parametrize("status,expect_se", [(1, True), (2, False), (7, False)])
def test_both_flags_set_resolved_by_job_status(status, expect_se):
    _, out = run([person(True, True, 7, 27, status, minutes=2400, pay=1500, seh=30, sei=500)])
    assert bool(out.loc[0, SE]) is expect_se
    assert bool(out.loc[0, E]) is (not expect_se)
    assert out.loc[0, STATUS] == (1 if expect_se else 2)


# 2026-11-27: the model generates job status almost independently of the flags, so a worker with a non-working
# status (3-97) was kept as it was: only 1 in 4 synthetic self-employed had status 1 (training: 96%), and the
# cohort, which reads job status, got far too few self-employed and employees. Workers now always get the
# working status of their flag.
@pytest.mark.parametrize("status", [3, 4, 5, 6, 7, 8, 9, 10, 97])
def test_self_employed_with_non_working_status_gets_status_1(status):
    _, out = run([person(True, False, 14, 18, status, seh=30, sei=500)])
    assert out.loc[0, STATUS] == 1


@pytest.mark.parametrize("status", [3, 4, 5, 6, 7, 8, 9, 10, 97])
def test_employee_with_non_working_status_gets_status_2(status):
    _, out = run([person(False, True, 7, 27, status, minutes=2400, pay=1500)])
    assert out.loc[0, STATUS] == 2


def test_every_repaired_worker_has_the_status_of_their_flag():
    rows = [person(True, False, 14, 18, s, seh=30, sei=500) for s in (2, 4, 7)] + \
           [person(False, True, 7, 27, s, minutes=2400, pay=1500) for s in (1, 3, 8)] + \
           [person(True, True, 0, 0, 6, minutes=600, pay=200, seh=10, sei=50)]
    _, out = run(rows)
    assert out.loc[out[SE].astype(bool), STATUS].eq(1).all()
    assert out.loc[out[E].astype(bool), STATUS].eq(2).all()
    assert validate(COLS, out).all()


def test_valid_rows_are_unchanged():
    df, out = run([])
    pd.testing.assert_frame_equal(out, df, check_dtype=False)


def test_all_repaired_rows_are_valid():
    rows = [person(False, False, 7, 27, 2), person(False, True, 0, 0, 1, minutes=600, pay=200),
            person(True, False, 0, 3, 2, seh=10, sei=-50), person(True, True, 0, 0, 5, minutes=600, pay=200)]
    _, out = run(rows)
    assert validate(COLS, out).all(), out[~validate(COLS, out)]


def test_without_donors_unrepairable_rows_are_left_for_reject_sampling():
    # an employee with no codes and no employee in the batch to copy from: left invalid, not invented
    df = pd.DataFrame([person(False, True, 0, 0, 2, minutes=600, pay=200), person(False, False, 0, 0, 4)])
    out = EmploymentConstraint(COLS).reverse_transform(df.copy())
    assert not validate(COLS, out).iloc[0]
    assert validate(COLS, out).iloc[1]


def test_works_without_second_job_column():
    cols = COLS[:-1]
    df = pd.DataFrame([person(False, False, 7, 27, 2)] + DONORS).drop(columns=SECOND)
    out = EmploymentConstraint(cols).reverse_transform(df)
    assert validate(cols, out, has_second_job=False).all()


def test_repair_is_reproducible_with_numpy_seed():
    rows = [person(False, True, 0, 0, 2, minutes=600, pay=200)] * 20
    _, a = run(rows, seed=3)
    _, b = run(rows, seed=3)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- rounding to increments

INCREMENTS = {MIN: 15, PAY: 10, SEI: 10, SECOND: 10}


def rounded(**kw):
    df = pd.DataFrame([person(**kw)] + DONORS)
    return EmploymentConstraint(COLS, increments=INCREMENTS).reverse_transform(df).iloc[0]


@pytest.mark.parametrize("minutes", [1, 10, 15, 40, 59])
def test_employee_minutes_never_below_one_hour(minutes):
    # nobody in the training data works 1-59 minutes a week (smallest is 60), and
    # cleanSyntheticData.R drops whole households with 0 < hours_week_e < 1
    r = rounded(se=False, e=True, nssec=7, sic=27, status=2, minutes=minutes, pay=500)
    assert r[MIN] == 60


@pytest.mark.parametrize("minutes,expected", [(70, 75), (100, 105), (2401, 2400)])
def test_employee_minutes_above_one_hour_round_to_15(minutes, expected):
    r = rounded(se=False, e=True, nssec=7, sic=27, status=2, minutes=minutes, pay=500)
    assert r[MIN] == expected


def test_small_positive_pay_rounds_up_to_one_increment():
    r = rounded(se=False, e=True, nssec=7, sic=27, status=2, minutes=600, pay=3)
    assert r[PAY] == 10


# 2026-11-27: the round-up-to-one-increment rule was applied to every rounded column. A worker's second-job and
# self-employment income may be 0 (in training 94% / 86% of workers have none), so near-zero model output there
# piled up at 10: 77% of positive second-job incomes and 21% of positive self-employment incomes were exactly 10
# (training: 1% and 2%). Only the columns that decide employment status (employee minutes and pay) are floored.
@pytest.mark.parametrize("second", [1, 3, 4.9])
def test_small_second_job_income_rounds_to_zero(second):
    r = rounded(se=False, e=True, nssec=7, sic=27, status=2, minutes=600, pay=500, second=second)
    assert r[SECOND] == 0


@pytest.mark.parametrize("sei", [1, 3, 4.9, -3])
def test_small_self_employment_income_rounds_to_zero(sei):
    r = rounded(se=True, e=False, nssec=14, sic=18, status=1, seh=20, sei=sei)
    assert r[SEI] == 0


@pytest.mark.parametrize("col,value,expected", [(SECOND, 6, 10), (SECOND, 234, 230)])
def test_second_job_income_still_rounds_to_10(col, value, expected):
    r = rounded(se=False, e=True, nssec=7, sic=27, status=2, minutes=600, pay=500, second=value)
    assert r[col] == expected


def test_self_employment_loss_still_rounds_to_10():
    r = rounded(se=True, e=False, nssec=14, sic=18, status=1, seh=20, sei=-127)
    assert r[SEI] == -130


def test_rounded_small_incomes_keep_rows_valid():
    df = pd.DataFrame([person(False, True, 7, 27, 2, minutes=600, pay=3, second=2),
                       person(True, False, 14, 18, 1, seh=20, sei=2)] + DONORS)
    out = EmploymentConstraint(COLS, increments=INCREMENTS).reverse_transform(df)
    assert validate(COLS, out).all()


# ---------------------------------------------------------------- structural zeros (2026-11-29)
# transform() replaces the structural zeros (e.g. an employee's self-employment income) before the model is fitted.
# The replacement was the median + 1 over everybody *outside* the group, mostly non-workers with 0, so it was 1 for
# 92% of rows: the model generated ~1 for the self-employed too (only 4-14% had self-employment income above 10;
# training 91-94%) and overtime piled up at 1 hour. A constant from inside the group (the median) failed the same
# way (a retrained a1+ gave 94% of the self-employed exactly the filler income). The structural zeros are now
# filled with values drawn from the real people of the group, so the column has the real distribution.

def _training_frame():
    rows = [person(False, True, 7, 27, 2, minutes=m, pay=p) for m, p in [(1200, 600), (2400, 1500), (3000, 2500)]] + \
           [person(True, False, 14, 18, 1, seh=h, sei=i) for h, i in [(20, 300), (40, 1000), (60, -400)]] + \
           [person(False, False, 0, 0, 4)] * 30
    rows[2][OT] = 6
    rows[1][SECOND] = 200
    return pd.DataFrame(rows)


def _real(df, mask, cols):
    return set(map(tuple, df.loc[mask, cols].to_numpy().tolist()))


def test_transform_fills_self_employment_columns_with_rows_of_the_self_employed():
    df = _training_frame()
    out = EmploymentConstraint(COLS).transform(df)
    se = df[SE].astype(bool)
    assert _real(out, ~se, [SEH, SEI]) <= _real(df, se, [SEH, SEI])   # (hours, income) pairs kept together
    assert len(_real(out, ~se, [SEH, SEI])) > 1                        # not one constant


def test_transform_fills_employment_columns_with_rows_of_employees():
    df = _training_frame()
    out = EmploymentConstraint(COLS).transform(df)
    e = df[E].astype(bool)
    assert _real(out, ~e, [MIN, PAY, OT]) <= _real(df, e, [MIN, PAY, OT])
    assert len(_real(out, ~e, [MIN, PAY, OT])) > 1


def test_transform_fills_second_job_of_non_workers_from_workers():
    df = _training_frame()
    out = EmploymentConstraint(COLS).transform(df)
    working = df[SE].astype(bool) | df[E].astype(bool)
    assert set(out.loc[~working, SECOND]) <= set(df.loc[working, SECOND])
    assert out.loc[working, SECOND].tolist() == df.loc[working, SECOND].tolist()


def test_transform_keeps_the_real_values():
    df = _training_frame()
    out = EmploymentConstraint(COLS).transform(df)
    se, e = df[SE].astype(bool), df[E].astype(bool)
    pd.testing.assert_frame_equal(out.loc[se, [SEH, SEI]], df.loc[se, [SEH, SEI]])
    pd.testing.assert_frame_equal(out.loc[e, [MIN, PAY, OT]], df.loc[e, [MIN, PAY, OT]])


def test_transform_is_reproducible():
    df = _training_frame()
    np.random.seed(1)
    a = EmploymentConstraint(COLS).transform(df)
    np.random.seed(2)
    b = EmploymentConstraint(COLS).transform(df)
    pd.testing.assert_frame_equal(a, b)


def test_reverse_transform_undoes_transform():
    df = _training_frame()
    c = EmploymentConstraint(COLS)
    pd.testing.assert_frame_equal(c.reverse_transform(c.transform(df)), df, check_dtype=False)


def test_transform_without_any_self_employed_fills_with_zero():
    df = _training_frame()
    df = df[~df[SE].astype(bool)].reset_index(drop=True)
    out = EmploymentConstraint(COLS).transform(df)
    assert out[[SEH, SEI]].eq(0).all().all()


def test_transform_without_second_job_column():
    df = _training_frame().drop(columns=SECOND)
    out = EmploymentConstraint(COLS[:-1]).transform(df)
    se = df[SE].astype(bool)
    assert set(out.loc[~se, SEI]) <= {300, 1000, -400}


# ---------------------------------------------------------------- workers' job status (2026-11-29)
# Fix B (2026-11-27) gave every worker status 1/2. In training 2.0% of adults are workers with another status
# (18% of students work), so the cohort lost them from "other student/unemployed" (0.94 -> 0.80 of the census).
# The constraint now learns P(status | employee or self-employed, age band) from the training data in fit(), and
# draws each sampled worker's status from it. The model's own status for workers is ignored: it is nearly
# independent of the flags and only weakly related to age.

AGE = "ordinal_person_age_a0"


def _with_age(rows, ages):
    df = pd.DataFrame(rows)
    df[AGE] = ages
    return df


def _status_training():
    # young employees: half are students (status 7); older employees all status 2; self-employed: 80% status 1
    rows, ages = [], []
    for i in range(100):
        rows.append(person(False, True, 7, 27, 7 if i % 2 else 2, minutes=600, pay=300))
        ages.append(19)
        rows.append(person(False, True, 7, 27, 2, minutes=2400, pay=1500))
        ages.append(45)
        rows.append(person(True, False, 14, 18, 5 if i % 5 == 0 else 1, seh=40, sei=1000))
        ages.append(45)
        rows.append(person(False, False, 0, 0, 4))
        ages.append(70)
    return _with_age(rows, ages)


def _fitted():
    # 2026-12-07: these tests are about the workers' status draw, so the flags are left as given (no work-kind table;
    # the calibration of the flags is tested below)
    c = EmploymentConstraint(COLS)
    c.fit(_status_training(), None)
    c.work_kind = None
    return c


def _sample(c, n, se, e, status, age, seed=0):
    kw = dict(minutes=600, pay=300) if e else dict(seh=40, sei=1000) if se else {}
    rows = [person(se, e, 14 if se else 7 if e else 0, 18 if se else 27 if e else 0, status, **kw)] * n
    np.random.seed(seed)
    return c.reverse_transform(_with_age(rows, [age] * n))


def test_fitted_young_employees_get_student_status_as_often_as_in_training():
    out = _sample(_fitted(), 2000, False, True, 2, 19)
    assert set(out[STATUS]) == {2, 7}
    assert 0.45 < out[STATUS].eq(7).mean() < 0.55


def test_fitted_older_employees_keep_status_2():
    out = _sample(_fitted(), 500, False, True, 7, 45)
    assert out[STATUS].eq(2).all()


def test_fitted_self_employed_get_status_from_training():
    out = _sample(_fitted(), 2000, True, False, 2, 45)
    assert set(out[STATUS]) == {1, 5}
    assert 0.15 < out[STATUS].eq(5).mean() < 0.25


def test_fitted_age_band_not_in_training_falls_back_to_all_ages():
    # no self-employed aged 19 in training: use the self-employed of every age
    out = _sample(_fitted(), 2000, True, False, 1, 19)
    assert set(out[STATUS]) == {1, 5}


def test_fitted_non_workers_keep_their_status():
    out = _sample(_fitted(), 200, False, False, 6, 30)
    assert out[STATUS].eq(6).all()


def test_fitted_drawn_rows_stay_valid():
    c = _fitted()
    rows = [person(False, True, 7, 27, s, minutes=600, pay=300) for s in (1, 2, 4, 7)] + \
           [person(True, False, 14, 18, s, seh=20, sei=100) for s in (1, 2, 3)] + \
           [person(False, False, 0, 0, 2), person(False, False, 0, 0, 4)]   # the second is the donor for the first
    np.random.seed(1)
    out = c.reverse_transform(_with_age(rows * 50, [19, 45, 70, 30, 19, 45, 70, 30, 70] * 50))
    assert validate(COLS, out).all()


def test_fitted_draw_is_reproducible_with_numpy_seed():
    c = _fitted()
    a = _sample(c, 300, False, True, 2, 19, seed=4)
    b = _sample(c, 300, False, True, 2, 19, seed=4)
    pd.testing.assert_frame_equal(a, b)


def test_fit_without_age_column_draws_by_kind_only():
    c = EmploymentConstraint(COLS)
    c.fit(_status_training().drop(columns=AGE), None)
    c.work_kind = None
    rows = [person(False, True, 7, 27, 2, minutes=600, pay=300)] * 4000
    np.random.seed(0)
    out = c.reverse_transform(pd.DataFrame(rows))
    assert 0.2 < out[STATUS].eq(7).mean() < 0.3   # 50 students of 200 employees


def test_unfitted_constraint_gives_workers_status_1_or_2():
    # models saved before 2026-11-29 have no status table and keep the 2026-11-27 behaviour
    c = EmploymentConstraint(COLS)
    out = c.reverse_transform(_with_age([person(False, True, 7, 27, 7, minutes=600, pay=300)] + DONORS, 19))
    assert out.loc[0, STATUS] == 2


# ---------------------------------------------------------------- who works, by age band (2026-12-07)
# The wider models draw the employed / self-employed flags almost independently of age and of the job status, so the
# constraint learns P(not working, self-employed, employee | age band) in fit() and, in each sampled batch, sets the
# flags to those shares, choosing the rows whose flags and status point that way.


def _kind_training():
    # age 45: 60% employees, 20% self-employed, 20% not working; age 70: all retired
    rows, ages = [], []
    for i in range(100):
        k = i % 5
        if k < 3:
            rows.append(person(False, True, 7, 27, 2, minutes=2400, pay=1500))
        elif k == 3:
            rows.append(person(True, False, 14, 18, 1, seh=40, sei=1000))
        else:
            rows.append(person(False, False, 0, 0, 6))
        ages.append(45)
        rows.append(person(False, False, 0, 0, 4))
        ages.append(70)
    return _with_age(rows, ages)


def _kind_fitted():
    c = EmploymentConstraint(COLS)
    c.fit(_kind_training(), None)
    return c


def _model_draws(n, age, seed=0):
    # what a poorly fitted model gives: flags and status at random, every column filled with real values
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        se, e = bool(rng.random() < 0.1), bool(rng.random() < 0.3)
        rows.append(person(se, e, 7, 27, int(rng.choice([1, 2, 4, 6])), minutes=2400, pay=1500, seh=40, sei=1000))
    return _with_age(rows, [age] * n)


def test_learn_work_kind_shares_by_age_band():
    t = learn_work_kind(COLS, _kind_training())
    band45, band70 = [b for b in t if b is not None]
    np.testing.assert_allclose(t[band45], [0.2, 0.2, 0.6])
    np.testing.assert_allclose(t[band70], [1, 0, 0])
    np.testing.assert_allclose(t[None], [0.6, 0.1, 0.3])


def test_calibrated_flags_have_the_training_shares_by_age():
    c = _kind_fitted()
    np.random.seed(0)
    out = c.reverse_transform(pd.concat([_model_draws(2000, 45), _model_draws(1000, 70, seed=1)], ignore_index=True))
    mid, old = out[AGE].eq(45), out[AGE].eq(70)
    assert abs(out.loc[mid, E].mean() - 0.6) < 0.01 and abs(out.loc[mid, SE].mean() - 0.2) < 0.01
    assert not (out.loc[old, E] | out.loc[old, SE]).any()


def test_calibration_picks_the_rows_the_model_points_to():
    c = _kind_fitted()
    # 10 rows aged 45: 2 with the self-employed flag and status 1, 6 with the employee flag and status 2, 2 neither
    rows = [person(True, False, 14, 18, 1, seh=40, sei=1000)] * 2 + \
           [person(False, True, 7, 27, 2, minutes=2400, pay=1500)] * 6 + [person(False, False, 0, 0, 6)] * 2
    np.random.seed(0)
    out = assign_work_kind(COLS, _with_age(rows, 45), c.work_kind)
    assert out[SE].tolist() == [True] * 2 + [False] * 8
    assert out[E].tolist() == [False] * 2 + [True] * 6 + [False] * 2


def test_calibration_takes_status_as_evidence():
    # the model gave nobody the self-employed flag, but some status 1: those become the self-employed
    c = _kind_fitted()
    rows = ([person(False, False, 0, 0, 1, seh=40, sei=1000)] * 2
            + [person(False, True, 7, 27, 2, minutes=2400, pay=1500)] * 8)
    np.random.seed(0)
    out = assign_work_kind(COLS, _with_age(rows, 45), c.work_kind)
    assert out[SE].tolist() == [True] * 2 + [False] * 8


def test_calibrated_rows_are_valid():
    c = _kind_fitted()
    np.random.seed(2)
    out = c.reverse_transform(pd.concat([_model_draws(500, 45), _model_draws(200, 70, seed=3)], ignore_index=True))
    assert validate(COLS, out).all()


def test_calibration_is_reproducible_with_numpy_seed():
    c = _kind_fitted()
    d = _model_draws(300, 45)
    np.random.seed(5)
    a = c.reverse_transform(d.copy())
    np.random.seed(5)
    b = c.reverse_transform(d.copy())
    pd.testing.assert_frame_equal(a, b)


def test_small_batches_keep_the_shares_on_average():
    # counts are rounded at random, so batches of 3 still give 20% self-employed on average
    c = _kind_fitted()
    np.random.seed(0)
    se = [c.reverse_transform(_model_draws(3, 45, seed=i))[SE].mean() for i in range(2000)]
    assert abs(np.mean(se) - 0.2) < 0.02


def test_unknown_age_uses_all_ages():
    c = _kind_fitted()
    np.random.seed(0)
    out = c.reverse_transform(_model_draws(3000, 45).assign(**{AGE: np.nan}))
    assert abs(out[E].mean() - 0.3) < 0.02 and abs(out[SE].mean() - 0.1) < 0.02


def test_models_without_the_table_keep_their_flags():
    c = _kind_fitted()
    c.work_kind = None
    d = _model_draws(500, 70)
    np.random.seed(0)
    out = c.reverse_transform(d.copy())
    both = d[SE] & d[E]
    pd.testing.assert_series_equal(out.loc[~both, E], d.loc[~both, E])
