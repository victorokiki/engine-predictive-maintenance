"""The 16:10 cover picture for the website card: one FD001 test engine's predicted remaining life against the truth.

    python -m rul.cover        # refits the FD001 boosted model with the parameters tuning chose
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data, features, models  # noqa: E402
from .run import FIGURES, RAW, RESULTS  # noqa: E402


def main() -> None:
    params = next(r["params"] for r in json.loads((RESULTS / "summary.json").read_text())["FD001"]["models"] if r["model"] == "boosted")
    s = data.load(RAW, "FD001")
    ftr, fte, cols = features.build(s.train, s.test, 1)
    model = models.make("boosted", **params).fit(ftr[cols], ftr.rul)
    fte["pred"] = np.clip(model.predict(fte[cols]), 0, None)
    last = fte.loc[fte.groupby("unit").cycle.idxmax()]
    near = last[last.rul_true <= 25]
    e = fte[fte.unit == int(near.loc[near.cycle.idxmax()].unit)]  # the same engine as the README figure
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(e.cycle, e.rul_true, color="#8a94a6", lw=2.5, label="True remaining life")
    ax.plot(e.cycle, e.pred, color="#2a6fdb", lw=2.5, label="Predicted")
    ax.axhline(models.ALERT_CYCLES, color="#e8833a", ls="--", lw=1.5, label=f"Service alert, {models.ALERT_CYCLES} cycles")
    ax.set(xlabel="Flight cycle", ylabel="Remaining life, cycles", ylim=(0, None))
    ax.legend(frameon=False, loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "cover.png", dpi=160)


if __name__ == "__main__":
    main()
