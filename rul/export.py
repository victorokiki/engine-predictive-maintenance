"""Fit the gradient-boosted model on one subset's training engines and save everything the prediction service needs.

    python -m rul.export                    # FD001 -> models/rul_boosted_FD001.joblib
    python -m rul.export --subset FD003

The hyperparameters are the ones cross-validation chose in results/summary.json (written by `python -m rul.run`), so this
step does no tuning of its own and leaves the published results and figures untouched. The bundle holds the fitted model,
the condition scaler, the feature list and metadata: the model version, the training subset, the scikit-learn version and
the test RMSE copied from results/summary.json. As a check, the exported model is scored again on the subset's test engines;
the export stops if that score does not match the one in results/summary.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn

from . import data, features, models
from .run import CONDITIONS, RAW, RESULTS, ROOT

MODEL_VERSION = "1.0.0"
MODEL_DIR = ROOT / "models"


def default_path(subset: str) -> Path:
    return MODEL_DIR / f"rul_boosted_{subset}.joblib"


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_bundle(subset: str = "FD001", raw: Path = RAW, summary_path: Path = RESULTS / "summary.json") -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))[subset]
    row = next(r for r in summary["models"] if r["model"] == "boosted")

    s = data.load(raw, subset)
    scaler = features.fit_scaler(s.train, CONDITIONS[subset])
    ftr = features.window_features(features.standardise(s.train, scaler), scaler.sensors)
    ftr["rul"] = np.minimum(s.train.rul.to_numpy(), features.RUL_CAP)
    cols = features.feature_columns(scaler.sensors)
    model = models.make("boosted", **row["params"]).fit(ftr[cols], ftr.rul)

    # Score the exported model the way models.evaluate does: each test engine at its last recorded cycle.
    fte = features.window_features(features.standardise(s.test, scaler), scaler.sensors)
    fte["rul_true"] = s.test.rul.to_numpy()
    last = fte.loc[fte.groupby("unit").cycle.idxmax()]
    rescored = round(models.rmse(last.rul_true, np.clip(model.predict(last[cols]), 0, None)), 2)
    if abs(rescored - row["test_rmse"]) > 0.01:
        raise RuntimeError(f"{subset}: exported model scores {rescored} on the test engines, results/summary.json says {row['test_rmse']}")

    return {
        "model": model,
        "scaler": scaler,
        "features": cols,
        "metadata": {
            "model_name": "gradient-boosted trees (scikit-learn HistGradientBoostingRegressor)",
            "model_version": MODEL_VERSION,
            "subset": subset,
            "flight_conditions": CONDITIONS[subset],
            "train_engines": int(s.train.unit.nunique()),
            "train_rows": int(len(ftr)),
            "params": row["params"],
            "sensors": list(scaler.sensors),
            "features": cols,
            "rul_cap_cycles": features.RUL_CAP,
            "service_threshold_cycles": models.ALERT_CYCLES,
            "min_cycles": features.TREND,
            "metrics_from_results_summary": {
                "cv_rmse": row["cv_rmse"],
                "test_rmse": row["test_rmse"],
                "test_rmse_capped": row["test_rmse_capped"],
                "phm08": row["phm08"],
                "test_engines": summary["engines"],
            },
            "test_rmse_rescored_at_export": rescored,
            "sklearn_version": sklearn.__version__,
            "code_commit": _git_commit(),
            "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_note": "NASA C-MAPSS simulated turbofan engines (a simulation with injected faults), not real aircraft data",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", default="FD001", choices=data.SUBSETS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or default_path(args.subset)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle(args.subset)
    joblib.dump(bundle, out, compress=3)
    meta = bundle["metadata"]
    print(f"saved {out} ({out.stat().st_size / 1024:.0f} KiB): {meta['subset']}, version {meta['model_version']}, "
          f"test RMSE rescored {meta['test_rmse_rescored_at_export']} (summary {meta['metrics_from_results_summary']['test_rmse']})")


if __name__ == "__main__":
    main()
