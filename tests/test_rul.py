"""Loader contracts, targets, features and scores on small made-up engines."""

import numpy as np
import pandas as pd
import pytest

from rul import data, features, models


def engine_rows(unit, cycles, wear=0.0, setting=(0.0, 0.0, 100.0)):
    rows = []
    for c in range(1, cycles + 1):
        sensors = [500.0 + wear * c + (i % 3) * 0.01 * c if i < 4 else 21.61 for i in range(21)]  # s5..s21 constant
        rows.append([unit, c, *setting, *sensors])
    return rows


def write(raw, name, train_units, test_units, answers):
    raw.mkdir(exist_ok=True)
    for kind, units in (("train", train_units), ("test", test_units)):
        with open(raw / f"{kind}_{name}.txt", "w") as f:
            for u, n in units.items():
                for r in engine_rows(u, n, wear=0.1):
                    f.write(" ".join(str(v) for v in r) + " \n")
    (raw / f"RUL_{name}.txt").write_text("".join(f"{a}\n" for a in answers))


@pytest.fixture
def raw(tmp_path):
    write(tmp_path / "raw", "FD001", {1: 50, 2: 60}, {1: 20, 2: 35}, [30, 5])
    return tmp_path / "raw"


def test_remaining_life_in_training_and_test(raw):
    s = data.load(raw, "FD001")
    e1 = s.train[s.train.unit == 1]
    assert e1.rul.iloc[0] == 49 and e1.rul.iloc[-1] == 0  # fails after its last cycle
    t1 = s.test[s.test.unit == 1]
    assert t1.rul.iloc[-1] == 30 and t1.rul.iloc[0] == 30 + 19  # the answer applies at the last recorded cycle


def test_contract_rejects_a_missing_answer(raw):
    (raw / "RUL_FD001.txt").write_text("30\n")
    with pytest.raises(data.ContractError, match="answers"):
        data.load(raw, "FD001")


def test_contract_rejects_skipped_cycles(raw):
    lines = (raw / "train_FD001.txt").read_text().splitlines()
    del lines[10]
    (raw / "train_FD001.txt").write_text("\n".join(lines) + "\n")
    with pytest.raises(data.ContractError, match="cycles"):
        data.load(raw, "FD001")


def test_constant_sensors_are_dropped_and_test_uses_training_statistics(raw):
    s = data.load(raw, "FD001")
    sc = features.fit_scaler(s.train, 1)
    assert sc.sensors == ["s1", "s2", "s3", "s4"]
    z = features.standardise(s.test, sc)
    # standardised with the training mean and spread, not the test's own
    expected = (s.test.s1.iloc[0] - s.train.s1.mean()) / s.train.s1.std()
    assert z.s1.iloc[0] == pytest.approx(expected)


def test_trend_is_the_least_squares_slope_of_recent_cycles():
    z = pd.DataFrame({"unit": 1, "cycle": range(1, 41), "s1": 3.0 * np.arange(40) + 7})
    f = features.window_features(z, ["s1"])
    assert f.s1_trend.iloc[-1] == pytest.approx(3.0)
    assert f.s1_mean.iloc[-1] == pytest.approx(np.mean(3.0 * np.arange(30, 40) + 7))
    assert f.s1_trend.iloc[0] == 0.0  # one point has no trend


def test_target_is_capped_but_truth_is_kept(raw):
    s = data.load(raw, "FD001")
    ftr, fte, cols = features.build(s.train, s.test, 1)
    assert ftr.rul.max() <= features.RUL_CAP
    assert (ftr.rul_true >= ftr.rul).all()
    assert "cycle" in cols and "rul" not in cols and "rul_true" not in cols


def test_phm08_score_by_hand():
    # one engine 13 cycles early, one 10 cycles late
    assert models.phm08_score([50, 50], [37, 60]) == pytest.approx((np.e - 1) + (np.e - 1))
    assert models.phm08_score([50], [50]) == 0.0
    assert models.phm08_score([50], [60]) > models.phm08_score([50], [40])  # late is worse than early


def test_alerts():
    a = models.alerts([10, 25, 80, 100], [12, 40, 20, 90], cycles=30)
    assert a == {"due": 2, "caught": 1, "missed": 1, "false_alarms": 1}
