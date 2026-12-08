# Engine predictive maintenance

How many more cycles can a turbofan engine run before it fails? A fair comparison of three models on NASA's C-MAPSS run-to-failure data.

> **Simulated data.** C-MAPSS is NASA's engine simulation with injected faults and sensor noise, not data from real engines.

## Results

| Subset | Model | Cross-validated RMSE | Test RMSE | Test RMSE, truth capped at 125 | PHM08 score | Engines due (≤ 30 cycles) | Caught | Missed | False alarms |
| --- | --- | --: | --: | --: | --: | --: | --: | --: | --: |
| FD001 | Training average | 41.7 | 43.1 | 41.9 | 33,629 | 25 | 0 | 25 | 0 |
| FD001 | Ridge regression | 19.2 | 21.1 | 20.0 | 974 | 25 | 11 | 14 | 0 |
| FD001 | Gradient-boosted trees | 13.9 | **15.2** | 13.9 | 402 | 25 | 18 | 7 | 1 |
| FD002 | Training average | 41.7 | 54.1 | 44.9 | 153,229 | 61 | 0 | 61 | 0 |
| FD002 | Ridge regression | 19.8 | 30.6 | 18.8 | 14,553 | 61 | 46 | 15 | 3 |
| FD002 | Gradient-boosted trees | 15.0 | **26.4** | 14.3 | 8,385 | 61 | 58 | 3 | 4 |
| FD003 | Training average | 40.6 | 45.1 | 43.7 | 57,950 | 20 | 0 | 20 | 0 |
| FD003 | Ridge regression | 18.5 | 21.2 | 19.9 | 1,329 | 20 | 11 | 9 | 0 |
| FD003 | Gradient-boosted trees | 11.8 | **15.2** | 13.3 | 397 | 20 | 19 | 1 | 1 |
| FD004 | Training average | 40.7 | 54.9 | 45.6 | 189,683 | 53 | 0 | 53 | 0 |
| FD004 | Ridge regression | 19.5 | 32.4 | 22.2 | 9,469 | 53 | 26 | 27 | 3 |
| FD004 | Gradient-boosted trees | 14.4 | **27.0** | 15.4 | 4,842 | 53 | 46 | 7 | 3 |

RMSE is in cycles, at each test engine's last recorded cycle. The subsets:
- FD001 and FD003: one flight condition. FD002 and FD004: six.
- FD001 and FD002: one fault, a compressor (HPC) fault. FD003 and FD004: two, the compressor and the fan.

- **Gradient-boosted trees win on every subset.** Their test error is a third to a half of the no-information baseline's, and 4 to 6 cycles below ridge regression's.
- **On FD002 and FD004 the test error is far above the cross-validated one.** At the end of their records, 22% and 27% of those test engines have more than 125 cycles left, more than the capped target lets a model predict. Against the capped truth, the usual convention in published work, the boosted model scores 14.3 and 15.4, close to cross-validation. So the gap comes from the cap, not from overfitting.
- **As a service alert** at a prediction of 30 cycles or less, the boosted model catches 141 of the 159 test engines within 30 cycles of failure across the four subsets, with 9 false alarms. For comparison, ridge regression catches 94.
- No deep-learning model is tried here. The point is a fair, reproducible comparison of simple and tree models, not a record.

![RMSE by subset and model](docs/figures/rmse_by_subset.png)

![Predicted and true remaining life, FD001](docs/figures/fd001_predicted_vs_true.png)

![One test engine through its record](docs/figures/fd001_engine_example.png)

## How it works

- **Loading** ([`data.py`](rul/data.py)): reads the four subsets and checks them before anything else runs. Each file must have 26 columns and no missing values. Engines must be numbered 1, 2, 3 … with cycles counting up from 1 without gaps, and there must be one answer per test engine. Training engines run to failure, so their remaining life is their last cycle minus the current one. A test engine's answer applies at its last recorded cycle.
- **Features** ([`features.py`](rul/features.py)):
  - FD002 and FD004 switch between six flight conditions, which move the sensors far more than wear does. The conditions are found by clustering the three operating settings, and each reading is standardised against the training mean and spread for its own condition.
  - Sensors that never change are dropped.
  - Each remaining sensor gives three features: its latest value, its mean over the last 10 cycles and its trend over the last 20. Every statistic comes from the training engines only.
- **Target:** remaining life capped at 125 cycles. Early in an engine's life, wear can't be seen in the sensors, so the cap stops the model chasing noise (Heimes, 2008). Test scores are given both against the true answers and against the answers capped the same way.
- **Models** ([`models.py`](rul/models.py)):
  - the training average, as a no-information baseline
  - ridge regression
  - gradient-boosted trees

  Each model is tuned by five-fold cross-validation split by engine, so no engine is in both halves. It is then fitted on all training engines and scored once on the test engines.
- **Scores:**
  - RMSE at each test engine's last cycle.
  - The PHM08 challenge score, which penalises late predictions (more life than is left) harder than early ones.
  - A service-alert check: how many engines within 30 cycles of failure an alert at a prediction of 30 cycles or less would catch, and how many false alarms it would give.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest
.venv/bin/python -m rul.run
```

The data are not in this repository. Download `CMAPSSData.zip` from [NASA's open data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) and extract its `.txt` files into `data/raw/`. NASA's readme gives FD004 as 248 training and 249 test engines. The files hold the reverse, 249 training and 248 test, and agree with each other.

## Prediction service

The FD001 gradient-boosted model is also served over HTTP with FastAPI ([`api.py`](rul/api.py)).

> **Simulated engines, not real aircraft.** The model learned from NASA's C-MAPSS simulation. Its predictions say nothing about any real engine, and the service is a demonstration of model deployment, not a maintenance tool.

**1. Build the model file.** [`export.py`](rul/export.py) fits the boosted model on the FD001 training engines with the parameters cross-validation already chose in `results/summary.json`, so it does no tuning and changes none of the results above. It saves the model, the condition scaler, the feature list and metadata (model version, training subset, scikit-learn version, code commit, and the test RMSE copied from `results/summary.json`) to `models/rul_boosted_FD001.joblib`, about 290 KB. As a check it scores the saved model on the 100 test engines again and stops if that doesn't match the published 15.19 cycles. Model files are build outputs and stay out of git; rebuild them with the same scikit-learn version that will load them.

```bash
.venv/bin/pip install -e ".[api,dev]"      # Windows: .venv\Scripts\pip
.venv/bin/python -m rul.export              # needs the data in data/raw; about 10 s; --subset FD002 etc. also works
.venv/bin/uvicorn rul.api:app --port 8000   # interactive docs at http://127.0.0.1:8000/docs
```

**2. Endpoints.**

| Method and path | Returns |
| --- | --- |
| `GET /health` | whether the service is up and a model is loaded |
| `GET /model` | subset, version, parameters, sensors, features, and the cross-validated and test RMSE from `results/summary.json` |
| `POST /predict` | one engine's predicted remaining life in cycles at the last cycle sent, and `service_due: true` when it is 30 cycles or less |
| `POST /predict/batch` | the same for up to 100 engines: `{"engines": [...]}` |

A request holds at least the engine's last 20 consecutive cycles, oldest first, because the longest feature (the sensor trend) looks back 20 cycles. Each cycle is one row of a C-MAPSS file: the cycle number since the engine entered service, the three operational settings and all 21 sensors. Missing sensors, fewer than 20 cycles, gaps in the cycle numbers, unknown fields, text where a number belongs, and NaN or infinite values each get a 422 response that names the field. Predictions never go much above 125 cycles, because the model was trained on remaining life capped there.

**3. A real call.** This request ([`examples/predict_request.json`](examples/predict_request.json)) is the last 20 recorded cycles, 284 to 303, of FD001 test engine 49, read from NASA's `test_FD001.txt`. It is the engine in the figure above. The service was started with the uvicorn command above and called with:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/predict_request.json
```

The response it gave ([`examples/predict_response.json`](examples/predict_response.json)):

```json
{"engine_id":"FD001-test-49","last_cycle":303,"predicted_rul_cycles":13.1,"service_due":true,"service_threshold_cycles":30,"rul_cap_cycles":125,"model_version":"1.0.0","subset":"FD001"}
```

NASA's answer file gives this engine 21 cycles left at cycle 303, so the prediction is about 8 cycles early and the service alert is correct. One engine says little on its own; the model's error over all 100 FD001 test engines is the 15.19 cycles in the results table.

The same request with only 10 cycles gave:

```json
{"detail":[{"type":"too_short","loc":["body","cycles"],"msg":"List should have at least 20 items after validation, not 10","input":[...]}]}
```

(the `input` echo is shortened here).

**4. Tests.** [`tests/test_api.py`](tests/test_api.py) uses FastAPI's TestClient. It checks `/health` with and without a model file, that `/model` reports the parameters and test RMSE in `results/summary.json`, and that a prediction for a real test engine matches the offline pipeline, with the full record or only its last 20 cycles. A batch call over all 100 FD001 test engines gives back the published test RMSE (15.19) and the 18 engines caught. The validation errors are checked as well. These tests need the data in `data/raw` and skip without it.

**5. Docker.** A [`Dockerfile`](Dockerfile) builds a slim image that runs uvicorn on port 8000, with packages pinned in [`requirements-api.txt`](requirements-api.txt) to the versions the model was exported and tested with. Run `python -m rul.export` first, since the image copies `models/`, then `docker build -t engine-rul .` and `docker run -p 8000:8000 engine-rul`. **The image has not been built or tested:** Docker was not installed on the machine this was written on.

## Data and credit

Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, Denver CO, October 2008. Published by NASA's Prognostics Center of Excellence. The catalogue lists no licence.

F. O. Heimes, "Recurrent neural networks for remaining useful life estimation", PHM08, 2008, for the 125-cycle cap.

## Licence

Code: MIT, see [LICENSE](LICENSE).
