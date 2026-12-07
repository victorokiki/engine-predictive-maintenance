"""Features from each engine's history, using only what was known at that cycle.

FD002 and FD004 switch between six flight conditions, which move every sensor far more than wear does. Each reading is
therefore standardised against the training mean and spread for its own condition; the conditions are found by clustering
the three operational settings of the training data. Sensors that do not change are dropped. For each remaining sensor the
features are its latest standardised value, its mean over the last WINDOW cycles and its trend (least-squares slope) over
the last TREND cycles. All statistics come from the training engines only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .data import SENSORS, SETTINGS

WINDOW = 10
TREND = 20
MIN_STD = 1e-3  # a sensor whose standardised spread across all training data is below this carries no information
RUL_CAP = 125  # the target is capped: early in life an engine's remaining life cannot be told apart (Heimes, 2008)


@dataclass
class Scaler:
    conditions: KMeans | None
    mean: pd.DataFrame  # per condition and sensor
    std: pd.DataFrame
    sensors: list[str]

    def condition(self, df: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(df), dtype=int) if self.conditions is None else self.conditions.predict(df[SETTINGS].to_numpy())


def fit_scaler(train: pd.DataFrame, n_conditions: int) -> Scaler:
    km = None
    if n_conditions > 1:
        km = KMeans(n_conditions, n_init=10, random_state=0).fit(train[SETTINGS].to_numpy())
    cond = np.zeros(len(train), dtype=int) if km is None else km.labels_
    grouped = train[SENSORS].groupby(cond)
    mean, std = grouped.mean(), grouped.std().replace(0, np.nan)
    z = (train[SENSORS] - mean.loc[cond].to_numpy()) / std.loc[cond].to_numpy()
    keep = [s for s in SENSORS if np.nan_to_num(z[s].std()) > MIN_STD and not std[s].isna().all()]
    return Scaler(km, mean, std, keep)


def standardise(df: pd.DataFrame, sc: Scaler) -> pd.DataFrame:
    cond = sc.condition(df)
    z = (df[sc.sensors] - sc.mean.loc[cond, sc.sensors].to_numpy()) / sc.std.loc[cond, sc.sensors].to_numpy()
    return pd.concat([df[["unit", "cycle"]].reset_index(drop=True), z.reset_index(drop=True).fillna(0.0)], axis=1)


def _slope(y: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    return float(np.dot(x, y - y.mean()) / np.dot(x, x))


def window_features(z: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """One row per engine and cycle: latest value, rolling mean and rolling trend of each sensor, and the cycle count."""
    g = z.groupby("unit", sort=False)
    out = {"unit": z.unit.to_numpy(), "cycle": z.cycle.to_numpy()}
    for s in sensors:
        out[f"{s}_last"] = z[s].to_numpy()
        out[f"{s}_mean"] = g[s].transform(lambda v: v.rolling(WINDOW, min_periods=1).mean()).to_numpy()
        out[f"{s}_trend"] = g[s].transform(lambda v: v.rolling(TREND, min_periods=2).apply(_slope, raw=True)).fillna(0.0).to_numpy()
    return pd.DataFrame(out)


def feature_columns(sensors: list[str]) -> list[str]:
    return ["cycle", *[f"{s}_{k}" for s in sensors for k in ("last", "mean", "trend")]]


def build(train: pd.DataFrame, test: pd.DataFrame, n_conditions: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    sc = fit_scaler(train, n_conditions)
    ftr = window_features(standardise(train, sc), sc.sensors)
    fte = window_features(standardise(test, sc), sc.sensors)
    ftr["rul"] = np.minimum(train.rul.to_numpy(), RUL_CAP)
    ftr["rul_true"] = train.rul.to_numpy()
    fte["rul_true"] = test.rul.to_numpy()
    return ftr, fte, feature_columns(sc.sensors)
