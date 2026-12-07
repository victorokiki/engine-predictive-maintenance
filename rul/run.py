"""Run every subset and write the results and figures.

    python -m rul.run          # data/raw -> results/summary.json, docs/figures/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data, features, models  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
COLOURS = {"mean": "#8a94a6", "linear": "#e8833a", "boosted": "#2a6fdb"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary, tests = {}, {}
    for name in data.SUBSETS:
        s = data.load(RAW, name)
        ftr, fte, cols = features.build(s.train, s.test, CONDITIONS[name])
        tests[name], summary[name] = models.evaluate(ftr, fte, cols)
        summary[name].update({"train_engines": int(s.train.unit.nunique()), "sensors_kept": len(cols) // 3})
        print(name, json.dumps(summary[name]["models"]), flush=True)

    # Test RMSE by subset and model
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.26
    for i, m in enumerate(models.GRIDS):
        vals = [next(r["test_rmse"] for r in summary[s]["models"] if r["model"] == m) for s in data.SUBSETS]
        ax.bar(np.arange(4) + (i - 1) * w, vals, w, color=COLOURS[m], label=m)
    ax.set_xticks(range(4), data.SUBSETS)
    ax.set_ylabel("RMSE at the last cycle, cycles")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "rmse_by_subset.png")

    # Predicted against true remaining life, FD001, last cycle of each test engine
    t = tests["FD001"]
    last = t.loc[t.groupby("unit").cycle.idxmax()]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(last.rul_true, last.boosted, s=12, color=COLOURS["boosted"])
    lim = [0, max(last.rul_true.max(), last.boosted.max()) + 10]
    ax.plot(lim, lim, color="#8a94a6", lw=1)
    ax.axhline(features.RUL_CAP, color="#e8833a", ls=":", lw=1)
    ax.set(xlabel="True remaining life, cycles", ylabel="Predicted, cycles", xlim=lim, ylim=lim, title="FD001 test engines, boosted model")
    ax.title.set_fontsize(9)
    save(fig, "fd001_predicted_vs_true.png")

    # One test engine through its record
    near = last[last.rul_true <= 25]  # engines whose record ends close to failure, so the alert line is crossed
    unit = int(near.loc[near.cycle.idxmax()].unit)  # the longest of those records
    e = t[t.unit == unit]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(e.cycle, e.rul_true, color="#8a94a6", label="True remaining life")
    ax.plot(e.cycle, e.boosted, color=COLOURS["boosted"], label="Boosted model")
    ax.axhline(models.ALERT_CYCLES, color="#e8833a", ls="--", lw=1, label=f"Service alert at {models.ALERT_CYCLES} cycles")
    ax.set(xlabel="Cycle", ylabel="Remaining life, cycles", title=f"FD001 test engine {unit}")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fd001_engine_example.png")

    summary["runtime_s"] = round(time.time() - t0)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done in", summary["runtime_s"], "s")


if __name__ == "__main__":
    main()
