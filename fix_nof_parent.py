#!/usr/bin/env python
"""
Post-step for cleanSyntheticData.R output (run by run_clean_merge.sh).

cleanSyntheticData.R sets nof_parent = 1 for every row from the "single" file and 2 for every row from the
"couple" file. flatten_for_cleaning.py puts a0/a1+ in the single file and the other 9 types in the couple
file, so m2/m3/m4 (unrelated adults, no couple) come out as 2. Downstream
(constructCohortFromCleanedCombined*.R, turingHhComposition) reads nof_parent == 2 as a couple, so set
them to 0. a*: 1, c* and mc* (which contain a couple): 2.

Usage: python fix_nof_parent.py FILE_OR_DIR [...]
"""
import os
import re
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from flatten_for_cleaning import HOUSEHOLD_ID_MAP

NOF_PARENT = {t: 1 if t.startswith("a") else 0 if re.match(r"^m\d", t) else 2 for t in HOUSEHOLD_ID_MAP}


def fix_file(path: str) -> None:
    tb = pq.read_table(path)
    htype = pc.cast(tb["category_household_type"], pa.int64())
    codes = pa.array([HOUSEHOLD_ID_MAP[t] for t in NOF_PARENT], pa.int64())
    values = pa.array(list(NOF_PARENT.values()), pa.int64())
    idx = pc.index_in(htype, value_set=codes)
    if pc.any(pc.is_null(idx)).as_py():
        raise ValueError(f"{path}: unknown or missing category_household_type")
    nof = pc.take(values, idx)
    tb = tb.set_column(tb.schema.get_field_index("nof_parent"), "nof_parent", pc.cast(nof, pa.int32()))
    tmp = path + ".tmp"
    pq.write_table(tb, tmp)
    os.replace(tmp, path)


def main():
    for arg in sys.argv[1:]:
        files = ([os.path.join(arg, f) for f in sorted(os.listdir(arg)) if f.endswith(".parquet")]
                 if os.path.isdir(arg) else [arg])
        for f in files:
            fix_file(f)
            print(f"INFO: nof_parent set from category_household_type - {f}", flush=True)


if __name__ == "__main__":
    main()
