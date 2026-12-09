"""Constants used by synthwave.dynamics.validator.

Restored from src/mortality_module/utils/constants.py, deleted in 0d682d0 (WIP: cumulative update).
"""
from typing import Annotated, Final, List

"""Current sex labels, only males and females are supported at the moment."""
SEX_LABELS: Final[Annotated[List[str], 2]] = ["f", "m"]

"""Current age groups, one for each year and a cumulative one for people aged 100 and older."""
AGE_GROUPS: Final[Annotated[List[str], 101]] = [str(i) for i in range(100)] + ["100 and over"]
