"""The prediction service, through FastAPI's TestClient, on real FD001 test engines.

Uses models/rul_boosted_FD001.joblib when it exists; otherwise builds the bundle from data/raw into a temporary folder.
Skipped when FastAPI or the C-MAPSS files are not installed.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from rul import data, features, models  # noqa: E402
from rul.api import MIN_CYCLES, create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODEL = ROOT / "models" / "rul_boosted_FD001.joblib"
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(not (RAW / "test_FD001.txt").exists(), reason="C-MAPSS files not in data/raw")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    if MODEL.exists():
        return MODEL
    from rul.export import build_bundle

    path = tmp_path_factory.mktemp("models") / "rul_boosted_FD001.joblib"
    joblib.dump(build_bundle("FD001"), path)
    return path


@pytest.fixture(scope="module")
def client(model_path):
    with TestClient(create_app(model_path)) as c:
        yield c


@pytest.fixture(scope="module")
def fd001():
    return data.load(RAW, "FD001").test


def history(test, unit, last=None):
    e = test[test.unit == unit]
    if last:
        e = e.tail(last)
    cols = ["cycle", *data.SETTINGS, *data.SENSORS]
    return {"engine_id": f"FD001-test-{unit}", "cycles": [{k: (int(v) if k == "cycle" else float(v)) for k, v in zip(cols, row)}
                                                          for row in e[cols].itertuples(index=False)]}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_loaded"] is True


def test_health_without_a_model(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/model").status_code == 503


def test_model_metadata_comes_from_results_summary(client):
    meta = client.get("/model").json()
    boosted = next(r for r in SUMMARY["FD001"]["models"] if r["model"] == "boosted")
    assert meta["subset"] == "FD001" and meta["model_version"]
    assert meta["metrics_from_results_summary"]["test_rmse"] == boosted["test_rmse"]
    assert meta["metrics_from_results_summary"]["cv_rmse"] == boosted["cv_rmse"]
    assert meta["params"] == boosted["params"]
    assert meta["features"][0] == "cycle" and len(meta["features"]) == 1 + 3 * SUMMARY["FD001"]["sensors_kept"]


def test_prediction_for_a_real_test_engine_matches_the_offline_pipeline(client, fd001, model_path):
    unit = 31
    r = client.post("/predict", json=history(fd001, unit))
    assert r.status_code == 200, r.text
    body = r.json()
    bundle = joblib.load(model_path)
    z = features.standardise(fd001, bundle["scaler"])
    f = features.window_features(z, bundle["scaler"].sensors)
    expected = float(np.clip(bundle["model"].predict(f[f.unit == unit][bundle["features"]].iloc[[-1]])[0], 0, None))
    assert body["predicted_rul_cycles"] == pytest.approx(expected, abs=0.05)
    assert body["last_cycle"] == int(fd001[fd001.unit == unit].cycle.max())
    assert body["service_due"] == (body["predicted_rul_cycles"] <= 30)
    assert body["engine_id"] == f"FD001-test-{unit}" and body["subset"] == "FD001"
    # only the last MIN_CYCLES cycles matter, so sending just those gives the same answer
    short = client.post("/predict", json=history(fd001, unit, last=MIN_CYCLES)).json()
    assert short["predicted_rul_cycles"] == body["predicted_rul_cycles"]


def test_batch_over_all_fd001_test_engines_reproduces_the_published_rmse(client, fd001):
    units = sorted(fd001.unit.unique())
    r = client.post("/predict/batch", json={"engines": [history(fd001, u, last=MIN_CYCLES) for u in units]})
    assert r.status_code == 200, r.text
    pred = np.array([p["predicted_rul_cycles"] for p in r.json()["predictions"]])
    truth = fd001.loc[fd001.groupby("unit").cycle.idxmax()].sort_values("unit").rul.to_numpy()
    published = next(m for m in SUMMARY["FD001"]["models"] if m["model"] == "boosted")
    assert models.rmse(truth, pred) == pytest.approx(published["test_rmse"], abs=0.05)
    assert models.alerts(truth, pred)["caught"] == published["caught"]


def errors(r):
    assert r.status_code == 422, r.text
    return r.json()["detail"]


def test_missing_sensor_is_named(client, fd001):
    body = history(fd001, 1, last=MIN_CYCLES)
    del body["cycles"][3]["s7"]
    detail = errors(client.post("/predict", json=body))
    assert any(d["type"] == "missing" and d["loc"] == ["body", "cycles", 3, "s7"] for d in detail)


def test_too_few_cycles(client, fd001):
    detail = errors(client.post("/predict", json=history(fd001, 1, last=MIN_CYCLES - 1)))
    assert any(d["type"] == "too_short" and d["loc"] == ["body", "cycles"] for d in detail)


def test_wrong_type(client, fd001):
    body = history(fd001, 1, last=MIN_CYCLES)
    body["cycles"][0]["s2"] = "hot"
    body["cycles"][1]["cycle"] = 2.5
    detail = errors(client.post("/predict", json=body))
    locs = {tuple(d["loc"]): d["type"] for d in detail}
    assert locs[("body", "cycles", 0, "s2")] == "float_parsing"
    assert locs[("body", "cycles", 1, "cycle")] == "int_from_float"


def test_gaps_unknown_fields_and_non_finite_values_are_rejected(client, fd001):
    body = history(fd001, 1, last=MIN_CYCLES + 1)
    del body["cycles"][5]  # still MIN_CYCLES long, but with a gap
    assert "consecutive" in errors(client.post("/predict", json=body))[0]["msg"]

    body = history(fd001, 1, last=MIN_CYCLES)
    body["cycles"][0]["s22"] = 1.0
    assert errors(client.post("/predict", json=body))[0]["type"] == "extra_forbidden"

    body = history(fd001, 1, last=MIN_CYCLES)
    body["cycles"][0]["s9"] = float("nan")  # json.dumps writes NaN, which Python's JSON parser accepts
    r = client.post("/predict", content=json.dumps(body), headers={"content-type": "application/json"})
    assert errors(r)[0]["type"] == "finite_number"
