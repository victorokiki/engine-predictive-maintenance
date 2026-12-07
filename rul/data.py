"""Load NASA's C-MAPSS turbofan files and check them.

Each subset (FD001 to FD004) has a training file, where every engine runs until it fails, a test file, where each engine's
record stops some time before failure, and the true remaining useful life (RUL) of each test engine at its last cycle.
The data are simulated (NASA's C-MAPSS engine model with injected faults and sensor noise), not from real engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SETTINGS = ["setting1", "setting2", "setting3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


class ContractError(Exception):
    """The files break a rule the rest of the code relies on."""


@dataclass(frozen=True)
class Subset:
    name: str
    train: pd.DataFrame  # with rul: cycles left before failure
    test: pd.DataFrame  # with rul, from the answer file


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ContractError(f"{path.name}: {df.shape[1]} columns, expected {len(COLUMNS)}")
    df.columns = COLUMNS
    if df.isna().any().any():
        raise ContractError(f"{path.name}: missing values")
    units = sorted(df.unit.unique())
    if units != list(range(1, len(units) + 1)):
        raise ContractError(f"{path.name}: engine numbers are not 1 to {len(units)}")
    steps = df.groupby("unit").cycle.agg(lambda c: c.iloc[0] == 1 and (c.diff().dropna() == 1).all())
    if not steps.all():
        raise ContractError(f"{path.name}: engines {list(steps[~steps].index[:5])} do not count cycles 1, 2, 3 ...")
    return df.astype({"unit": int, "cycle": int})


def load(raw: Path, name: str) -> Subset:
    train = _read(raw / f"train_{name}.txt")
    test = _read(raw / f"test_{name}.txt")
    answers = pd.read_csv(raw / f"RUL_{name}.txt", sep=r"\s+", header=None)[0]
    if len(answers) != test.unit.nunique():
        raise ContractError(f"{name}: {len(answers)} answers for {test.unit.nunique()} test engines")
    if (answers < 0).any():
        raise ContractError(f"{name}: negative remaining life in the answers")
    train["rul"] = train.groupby("unit").cycle.transform("max") - train.cycle
    last = test.groupby("unit").cycle.transform("max")
    test["rul"] = test.unit.map(dict(zip(range(1, len(answers) + 1), answers))) + last - test.cycle
    return Subset(name, train, test)
