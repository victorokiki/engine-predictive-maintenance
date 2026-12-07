"""Three models, compared fairly: tuned by cross-validation over training engines only, then scored once on the test engines.

  mean       the average capped remaining life of the training rows: what you get knowing nothing about the engine
  linear     ridge regression on the features
  boosted    gradient-boosted trees on the same features

Each test engine is scored at its last recorded cycle, against its true remaining life from NASA's answer file, and again
against that life capped like the training target. The second is the usual convention; the first is what a maintenance
planner would see, and it is worse wherever engines have more than RUL_CAP cycles left.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import RUL_CAP

ALERT_CYCLES = 30  # send an engine for service when its predicted remaining life is this or less

GRIDS = {
    "mean": [{}],
    "linear": [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)],
    "boosted": [{"learning_rate": lr, "max_leaf_nodes": n, "min_samples_leaf": m}
                for lr, n, m in product((0.05, 0.1), (15, 31), (20, 100))],
}


def make(name: str, **p):
    if name == "mean":
        return DummyRegressor()
    if name == "linear":
        return make_pipeline(StandardScaler(), Ridge(**p))
    return HistGradientBoostingRegressor(max_iter=300, random_state=0, **p)


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def phm08_score(true, pred) -> float:
    """The PHM08 challenge score: exponential in the error, and harsher on late predictions (predicting more life than is
    left) than on early ones. d = predicted - true; each engine adds exp(-d/13) - 1 if early, exp(d/10) - 1 if late."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def tune(name: str, train: pd.DataFrame, cols: list[str], folds: int = 5) -> tuple[dict, float]:
    """The grid point with the lowest cross-validated RMSE; folds split by engine so no engine is in both halves."""
    best = None
    for p in GRIDS[name]:
        errs = []
        for tr, va in GroupKFold(folds).split(train, groups=train.unit):
            m = make(name, **p).fit(train.iloc[tr][cols], train.iloc[tr].rul)
            errs.append(rmse(train.iloc[va].rul, np.clip(m.predict(train.iloc[va][cols]), 0, None)))
        score = float(np.mean(errs))
        if best is None or score < best[1]:
            best = (p, score)
    return best


def alerts(true, pred, cycles: int = ALERT_CYCLES) -> dict:
    t, p = np.asarray(true) <= cycles, np.asarray(pred) <= cycles
    return {"due": int(t.sum()), "caught": int((t & p).sum()), "missed": int((t & ~p).sum()), "false_alarms": int((~t & p).sum())}


def evaluate(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Tune, fit on all training engines, and score each model at every test engine's last cycle."""
    last = test.loc[test.groupby("unit").cycle.idxmax()].sort_values("unit")
    preds, rows = {}, []
    for name in GRIDS:
        params, cv = tune(name, train, cols)
        model = make(name, **params).fit(train[cols], train.rul)
        test[name] = np.clip(model.predict(test[cols]), 0, None)
        p = test.loc[last.index, name]
        preds[name] = p.to_numpy()
        rows.append({"model": name, "params": params, "cv_rmse": round(cv, 2), "test_rmse": round(rmse(last.rul_true, p), 2),
                     "test_rmse_capped": round(rmse(np.minimum(last.rul_true, RUL_CAP), p), 2),
                     "phm08": round(phm08_score(last.rul_true, p), 1), **alerts(last.rul_true, p)})
    return test, {"engines": int(len(last)), "share_over_cap": round(float((last.rul_true > RUL_CAP).mean()), 3), "models": rows}
