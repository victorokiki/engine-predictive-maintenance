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

## Data and credit

Data: A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, Denver CO, October 2008. Published by NASA's Prognostics Center of Excellence. The catalogue lists no licence.

F. O. Heimes, "Recurrent neural networks for remaining useful life estimation", PHM08, 2008, for the 125-cycle cap.
