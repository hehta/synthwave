#!/usr/bin/env python
"""
Bridge between the synthwave generator output and the HEED R cleaning pipeline
(cohortGeneration/9jun25/code/cleanSyntheticData.R).

The createDatasetFromTrainedModel_*.ipynb notebooks (and generate_parallel.py) write a hive-partitioned
parquet tree (partitioned on location / cars / ownership / central heating) containing every household
type mixed together, one small file per (type, mini-batch, micro-batch, partition).

cleanSyntheticData.R instead expects two flat directories, a "single" one and a "couple" one, whose files
it pairs 1:1, rbinds and cleans, using the legacy column names. Downstream
(constructCohortFromCleanedCombined*.R) treats every cleaned file as a complete synthetic population, so
every file pair must hold all 11 household types:
    single slot: a0, a1+                                   (R sets nof_parent = 1)
    couple slot: c0, c1, c2, c3+, m2, m3, mc3, m4, mc4     (R sets nof_parent = 2; fix_nof_parent.py then
                                                            sets 0 for m2/m3/m4, which have no couple)

For every mini-batch b this script writes
    <out>/sp{b+1}/single_{b+1}.parquet
    <out>/cl{b+1}/couple_{b+1}.parquet
(or single_{b+1}.{k}.parquet / couple_{b+1}.{k}.parquet, k = 1..splits, with --splits: the mini-batch's
micro-batches are cut into `splits` contiguous chunks, each still holding every type) and
  * restores the partition columns (they only live in the directory names),
  * adds category_household_type and total_children (= 0) to the types the generator writes without them,
  * blanks every child column except ids, age, sex and ethnic group. cleanSyntheticData.R recognises
    children by a missing category_location and copies the household columns (household_attrs()) onto
    them from the adults; the legacy data had NA in all other child columns, which downstream relies on
    ("all and only children have NA" highest qualification),
  * drops indicator_person_is_child (R derives indicator_is_child itself),
  * renames columns to the names cleanSyntheticData.R expects, with the legacy _a0 (single) / _a (couple)
    suffix that the R script strips,
  * adds hours_week_e = minutes_person_employment / 60,
  * converts id_* columns to strings (ids reach ~1e17, beyond the 2^53 that an R double can hold exactly,
    so numeric ids would collide in R).

Usage:
    python flatten_for_cleaning.py [--root DIR] [--out DIR] [--splits N] [--overwrite]
    python flatten_for_cleaning.py --print-household-attrs     # for run_clean_merge.sh
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

FILE_RE = re.compile(r"^part-(?P<type>[a-z]+\d*\+?)-(?P<minb>\d+)-(?P<micb>\d+)-\d+\.parquet$")

# same order as generator.HOUSEHOLD_ID_MAP (not imported: that pulls in torch/sdv)
HOUSEHOLD_ID_MAP = {_v: _i for _i, _v in enumerate(["a0", "a1+", "c0", "c1", "c2", "c3+",
                                                    "m2", "m3", "mc3", "m4", "mc4"])}
SINGLE_TYPES = ("a0", "a1+")
COUPLE_TYPES = tuple(t for t in HOUSEHOLD_ID_MAP if t not in SINGLE_TYPES)

# household-level columns (generator names); R copies these onto children from the household's adults
HOUSEHOLD_COLUMNS = ("category_household_location", "ordinal_household_total_cars",
                     "category_household_house_ownership", "indicator_household_has_central_heating",
                     "category_household_type", "total_children")
# the only person columns the generator predicts for children
CHILD_COLUMNS = ("ordinal_person_age", "indicator_person_sex", "category_person_ethnic_group")

# names that the generic "drop _person_/_household_" rule does not get right
SPECIFIC_RENAMES = {
    "category_household_location": "category_location",
    "category_household_type": "category_household_type",
    "category_person_legal_marital_status": "category_marital_status",
    "hours_person_self_employment": "hours_week_se",
    # cleanSyntheticData.R::fnFixColumnNames rewrites ^indicator_ -> indicator_is_
    # (and indicator_is_sex -> indicator_sex), so supply the pre-rewrite names
    "indicator_person_is_employed": "indicator_employed",
    "indicator_person_is_self_employed": "indicator_self_employed",
    "indicator_household_has_central_heating": "indicator_central_heating",
}
GENERIC_RE = re.compile(r"^([a-z]+)_(?:person|household)_")


def legacy_name(col: str) -> str:
    if col in SPECIFIC_RENAMES:
        return SPECIFIC_RENAMES[col]
    if col.startswith("id_"):
        return col
    return GENERIC_RE.sub(r"\1_", col)


def r_name(col: str) -> str:
    """The name cleanSyntheticData.R ends up with (its fnFixColumnNames)."""
    n = re.sub(r"^indicator_", "indicator_is_", legacy_name(col))
    return "indicator_sex" if n == "indicator_is_sex" else n


def household_attrs():
    """R names of the household columns: the vscHouseholdAttr list cleanSyntheticData.R joins onto children.
    Supplied up front (vscHouseholdAttr.rds) because R's own detection guesses it from the data and gets it
    wrong when a file pair has no children, or only one-adult households have children."""
    return [r_name(c) for c in HOUSEHOLD_COLUMNS]


def index_files(root: str):
    """Walk the hive tree once and bucket file paths by (type, mini-batch, micro-batch)."""
    buckets = defaultdict(list)
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            m = FILE_RE.match(f)
            if m:
                buckets[(m["type"], int(m["minb"]), int(m["micb"]))].append(os.path.join(dirpath, f))
    return buckets


QUALIFICATION_COLUMNS = ["category_person_full_highest_qualification"] + \
    [f"indicator_person_vocational_qualification_{i}" for i in range(1, 16)]


def highest_qualification(tb: pa.Table) -> pa.Array:
    """Understanding Society hiqual_dv (1 degree, 2 other higher degree, 3 A-level etc, 4 GCSE etc, 5 other
    qualification, 9 no qualification) from qfhigh (category_person_full_highest_qualification) and the 15
    vocational qualification flags. A vectorised copy of synthwave.utils.uk.alignment_census.map_qualification
    (tested against it). The cohort scripts' mapSynthVariable.csv maps this, as category_highest_qualification,
    to the census highest qualification - the generator does not produce it directly."""
    import numpy as np

    def _np(c, fill, typ):
        return pc.fill_null(pc.cast(tb[c], typ), fill).to_numpy(zero_copy_only=False)

    missing = np.logical_or.reduce([pc.is_null(tb[c]).to_numpy(zero_copy_only=False) for c in QUALIFICATION_COLUMNS])
    fq = _np("category_person_full_highest_qualification", 0, pa.int64())
    vq = {i: _np(f"indicator_person_vocational_qualification_{i}", False, pa.bool_()) for i in range(1, 16)}
    v11 = vq[11]
    a_levels = vq[5] | vq[10] | vq[12] | vq[13] | vq[14]
    v8or9 = vq[8] | vq[9]
    no_vq = ~np.logical_or.reduce([vq[i] for i in range(1, 16)])
    lower = np.select([v11, a_levels], [2, 3], 4)                     # 12, 14 (GCSE etc)
    lowest = np.select([v11, a_levels, v8or9], [2, 3, 4], 5)          # 13, 15
    out = np.select(
        [np.isin(fq, [1, 2]), np.isin(fq, [3, 4, 5]), np.isin(fq, [6, 7, 8, 9, 10, 11]),
         np.isin(fq, [12, 14]), np.isin(fq, [13, 15]), (fq == 96) & no_vq, fq == 96],
        [1, 2, np.where(v11, 2, 3), lower, lowest, 9, lowest], 0)
    return pa.array(out, pa.int8(), mask=missing | (out == 0))


def _set(tb, name, col):
    return tb.set_column(tb.schema.get_field_index(name), name, col)


def transform(tb: pa.Table, suffix: str, htype: str) -> pa.Table:
    if "id_household" not in tb.column_names:
        raise ValueError(
            "id_household missing from synthetic data - regenerate with the fixed "
            "Syntets.generate_schema (it previously dropped id_* columns)")

    # partition columns come back from hive paths: heating as "true"/"false" strings
    if "indicator_household_has_central_heating" in tb.column_names:
        col = tb["indicator_household_has_central_heating"]
        if pa.types.is_string(col.type) or pa.types.is_dictionary(col.type):
            tb = _set(tb, "indicator_household_has_central_heating", pc.equal(pc.cast(col, pa.string()), "true"))

    if "category_household_type" not in tb.column_names:
        tb = tb.append_column("category_household_type",
                              pa.array([HOUSEHOLD_ID_MAP[htype]] * tb.num_rows, pa.uint8()))
    if "total_children" not in tb.column_names:
        tb = tb.append_column("total_children", pa.array([0] * tb.num_rows, pa.uint8()))

    # hours_week_e from minutes
    if "minutes_person_employment" not in tb.column_names:
        raise ValueError("minutes_person_employment missing - cannot derive hours_week_e")
    hours = pc.divide(pc.cast(tb["minutes_person_employment"], pa.float64()), 60.0)
    tb = tb.append_column("hours_week_e", hours)

    # coarse highest qualification, which the cohort scripts need (blanked for children below)
    if all(c in tb.column_names for c in QUALIFICATION_COLUMNS):
        tb = tb.append_column("category_person_highest_qualification", highest_qualification(tb))

    # children: keep ids, age, sex, ethnic group; blank the rest (see module docstring)
    if "indicator_person_is_child" in tb.column_names:
        is_child = pc.fill_null(pc.cast(tb["indicator_person_is_child"], pa.bool_()), False)
        tb = tb.drop(["indicator_person_is_child"])
        if pc.any(is_child).as_py():
            for c in tb.column_names:
                if c in CHILD_COLUMNS or c.startswith("id_"):
                    continue
                tb = _set(tb, c, pc.if_else(is_child, pa.scalar(None, tb[c].type), tb[c]))

    # ids as strings
    for c in [c for c in tb.column_names if c.startswith("id_")]:
        tb = _set(tb, c, pc.cast(tb[c], pa.string()))

    new_names = [legacy_name(c) for c in tb.column_names]
    dupes = {n for n in new_names if new_names.count(n) > 1}
    if dupes:
        raise ValueError(f"column rename produced duplicates: {sorted(dupes)}")
    # cleanSyntheticData.R strips "_a$" from couple and "_a0$" from single column names
    # (the legacy layout). Append them so the strip restores identical names; without this
    # couple columns that naturally end in _a (e.g. ordinal_ghq_a) get mangled.
    return tb.rename_columns([n + suffix for n in new_names])


def read_type(files, root, htype, suffix):
    dataset = ds.dataset(files, format="parquet",
                         partitioning=ds.partitioning(flavor="hive"),
                         partition_base_dir=root)
    return transform(dataset.to_table(), suffix, htype)


def write_slot(parts, out_file):
    """Concatenate the per-type tables (same columns, possibly in another order / integer width)."""
    names = parts[0].column_names
    for p in parts[1:]:
        if set(p.column_names) != set(names):
            raise ValueError(f"column sets differ between household types: "
                             f"{sorted(set(p.column_names) ^ set(names))}")
    tb = pa.concat_tables([p.select(names) for p in parts], promote_options="permissive")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    tmp = out_file + ".tmp"
    pq.write_table(tb, tmp)
    os.replace(tmp, out_file)
    return tb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/storage/rfield/synthwave/synthDataset_v2/")
    ap.add_argument("--out", default="/storage/rfield/synthwave/cleanMerge/toClean/")
    ap.add_argument("--splits", type=int, default=1,
                    help="file pairs per mini-batch (each holds every type); R cleans up to 4 pairs at once")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--print-household-attrs", action="store_true",
                    help="print the R household attribute names, comma separated and quoted, and exit")
    args = ap.parse_args()

    if args.print_household_attrs:
        print(",".join(f'"{a}"' for a in household_attrs()))
        return

    if "/home" in os.path.abspath(args.out):
        sys.exit("refusing to write under /home - use /storage")

    print(f"INFO: indexing {args.root}", flush=True)
    buckets = index_files(args.root)
    batches = defaultdict(set)  # type -> {(minb, micb)}
    for t, b, m in buckets:
        batches[t].add((b, m))
    missing = [t for t in HOUSEHOLD_ID_MAP if t not in batches]
    if missing:
        sys.exit(f"ERROR: no data for household types {missing} in {args.root}")
    unknown = sorted(set(batches) - set(HOUSEHOLD_ID_MAP))
    if unknown:
        sys.exit(f"ERROR: unknown household types {unknown} in {args.root}")
    reference = batches["a0"]
    for t, bm in batches.items():
        if bm != reference:
            sys.exit(f"ERROR: {t} has different (mini, micro) batches from a0: "
                     f"{sorted(bm ^ reference)[:10]} ...")

    for b in sorted({b for b, _ in reference}):
        n = b + 1  # batch dirs are 1-based, as in the old sp1..sp10 / cl1..cl10
        micbs = sorted(m for bb, m in reference if bb == b)
        for k in range(args.splits):
            chunk = micbs[k * len(micbs) // args.splits:(k + 1) * len(micbs) // args.splits]
            tag = f"{n}" if args.splits == 1 else f"{n}.{k + 1}"
            for types, sub, stem, suffix in [(SINGLE_TYPES, f"sp{n}", "single", "_a0"),
                                             (COUPLE_TYPES, f"cl{n}", "couple", "_a")]:
                out_file = os.path.join(args.out, sub, f"{stem}_{tag}.parquet")
                if os.path.exists(out_file) and not args.overwrite:
                    print(f"INFO: exists, skipping - {out_file}", flush=True)
                    continue
                parts = []
                for t in types:
                    files = [f for m in chunk for f in buckets[(t, b, m)]]
                    parts.append(read_type(files, args.root, t, suffix))
                    print(f"INFO: {t} mini-batch {b} micro-batches {chunk[0]}-{chunk[-1]}: {len(files)} files, "
                          f"rows={parts[-1].num_rows}", flush=True)
                tb = write_slot(parts, out_file)
                print(f"INFO:   -> {out_file} rows={tb.num_rows} "
                      f"households={pc.count_distinct(tb['id_household' + suffix]).as_py()} "
                      f"cols={tb.num_columns}", flush=True)
    print("INFO: done")


if __name__ == "__main__":
    main()
