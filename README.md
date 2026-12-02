# Predictive Maintenance on NASA C-MAPSS FD001 (turbofan engines)

End-to-end predictive-maintenance project: **predict Remaining Useful Life (RUL)**, **raise failure alerts**, and **quantify the business value** versus run-to-failure and fixed-interval maintenance — with a REST API and a dashboard.

## 1. Problem
Unplanned engine failures are expensive (repair, collateral damage, downtime); servicing too early throws away useful life. Given the sensor history of an engine, we want to (a) estimate how many cycles it has left and (b) decide *when* to service it so that total cost is minimal.

## 2. Dataset
NASA C-MAPSS **FD001** (Saxena et al., PHM08): 100 training engines run to failure, 100 test engines truncated before failure, with the true RUL at the last test cycle in `RUL_FD001.txt`. One operating condition, one fault mode (HPC degradation), 21 sensors. Files are in `data/raw/` (no internet access is used).

## 3. Approach
| Step | What / why |
|---|---|
| Sensor screening | Drop sensors with ≤2 distinct values or std < 1e-3 on train: `sensor_1,5,6,10,16,18,19` (6 is a 2-valued flicker). The 3 operating settings are dropped too (single regime; `op_setting_3` is constant). **14 sensors kept.** |
| Labels | `rul = min(max_cycle − cycle, 125)` (clip in `config.RUL_CLIP`); alert label `fails_within_30 = RUL ≤ 30` (`config.ALERT_HORIZON`). |
| Features (183) | Per unit, **trailing-only** rolling mean / std / OLS slope over windows 5/10/20/30 + raw sensors + cycle. No centered windows, no future data (enforced by tests). |
| Validation | **GroupKFold by unit (5 folds)** — never by row. Scalers live inside sklearn Pipelines, so they are fit on training folds only. |
| Models | Mean predictor → Linear Regression (baseline) → Random Forest → XGBoost (4-config light grid, scored by CV). Best model chosen on **CV RMSE only**. |
| Test evaluation | Official protocol: predict at each test unit's **last cycle**, compare with `RUL_FD001.txt`. |
| Alert classifier | XGBoost classifier with threshold tuned on **out-of-fold** F1; compared with "predicted RUL ≤ 30" and logistic regression. |
| Explainability | Exact TreeSHAP: global importance + per-unit explanation (also returned by the API). |
| Business | 3 strategies simulated on the 100 full run-to-failure lives using out-of-fold predictions. |

## 4. Results

**Regression** (RUL clipped at 125; predictions clipped to [0,125]; test metrics against the raw `RUL_FD001.txt` values; lower is better)

| Model | CV RMSE (GroupKFold) | Test RMSE | Test MAE | Test NASA score |
|---|---|---|---|---|
| Mean predictor (reference) | 41.67 | 43.07 | 35.90 | 33,629 |
| **Linear Regression (baseline)** | 15.18 | 16.39 | 13.28 | 394 |
| Random Forest | 12.61 | 13.47 | 10.16 | 248 |
| **XGBoost (selected)** | **11.81** | **13.39** | **9.48** | 258 |

XGBoost cuts test RMSE by **18 %** and MAE by **29 %** vs. the linear baseline (RF has a slightly better NASA score; the two tree models are statistically close on 100 test units).

**Alert classifier** (`fails_within_30`, test set at last cycle, 25 positives of 100)

| Alert rule | Precision | Recall | F1 | Confusion matrix [[TN,FP],[FN,TP]] | OOF F1 |
|---|---|---|---|---|---|
| Logistic regression (p ≥ 0.5) | 0.86 | 1.00 | 0.93 | [[71,4],[0,25]] | – |
| Regressor: predicted RUL ≤ 30 | 1.00 | 1.00 | 1.00 | [[75,0],[0,25]] | 0.92 |
| **XGBoost classifier (p ≥ 0.73, selected)** | 0.92 | 0.96 | 0.94 | [[73,2],[1,24]] | 0.93 |

> The perfect F1 of the regression rule is a **small-sample result** (100 units; several units sit within 1–3 cycles of the 30-cycle boundary). The out-of-fold F1 on all 20k training rows (~0.92–0.93) is the more honest estimate. The production alert rule was chosen on OOF F1, not on the test set.

**Business impact** — 100 engines, out-of-fold predictions. ⚠️ **All costs are ASSUMPTIONS** (`config.CostAssumptions`): unplanned failure 50,000 + 10 downtime cycles × 1,000; planned service 10,000 + 2 cycles × 1,000; 100 per cycle of useful life discarded.

| Strategy | Total cost | Failures | Savings vs run-to-failure | Savings vs fixed interval |
|---|---|---|---|---|
| Run-to-failure (baseline) | 6,000,000 | 100 | – | – |
| Fixed interval (cost-optimal N = 145) | 2,009,400 | 4 | 66.5 % | – |
| **Predictive (service when predicted RUL < 30)** | **1,514,300** | **0** | **74.8 %** | **24.6 %** |
| Predictive, best threshold (RUL < 10) | 1,298,400* | 0 | 78.4 % | – |

\*threshold picked in-sample on the same OOF predictions — treat as optimistic; see the sweep chart. The fixed-interval baseline is *also* optimised in-sample (a deliberately strong baseline).

### Key figures
| | |
|---|---|
| ![sensor trends](reports/figures/01_sensor_trends_sample_units.png) | ![variance](reports/figures/02_sensor_variance.png) |
| ![corr](reports/figures/03_correlation_heatmap.png) | ![labels](reports/figures/04_rul_labels_and_lifetimes.png) |
| ![pred vs true](reports/figures/10_pred_vs_true_test.png) | ![oof](reports/figures/14_cv_oof_trajectory.png) |
| ![shap](reports/figures/12_shap_global.png) | ![shap unit](reports/figures/13_shap_unit_example.png) |
| ![cost](reports/figures/20_cost_by_strategy.png) | ![sweep](reports/figures/21_threshold_sweep.png) |

## 5. How to run

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pm.eda            # Phase 1 figures
python -m pm.train          # CV + tuning + test eval + SHAP + saves models/ and reports/ (~5 min on 4 CPUs)
python -m pm.cost           # business simulation (also run by pm.train)
pytest                      # 28 tests
uvicorn api.main:app        # API → http://localhost:8000/docs
streamlit run dashboard/app.py
python scripts/build_notebooks.py   # re-executes the thin notebooks
```
Trained artifacts (`models/`, `reports/*.csv`) are committed so the API and dashboard work right after cloning.

**API example**
```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"unit_id": 7, "cycles": [{"cycle": 1, "sensor_2": 642.1, "...": 0}]}'
```
`/predict` needs `cycle` and the 14 kept sensors (`/health` lists them) for the unit's recent cycles (≥30 recommended; older rows are ignored). It returns `predicted_rul`, `alert`, `alert_probability`, traffic-light `status`, and `top_sensors` (SHAP, per sensor).

**Docker**
```bash
docker build -t pm-turbofan . && docker run -p 8000:8000 pm-turbofan          # API
docker run -p 8501:8501 pm-turbofan streamlit run dashboard/app.py --server.address 0.0.0.0   # dashboard
# or both: docker compose up --build
```
> The Docker daemon was not available in the environment where this was built, so the Dockerfile was **not build-tested**; the same app code is covered by the API/dashboard tests.

## 6. Project layout
```
data/raw/  notebooks/ (01_eda, 02_modeling – thin)  src/pm/ (config, data, labels, features, train, evaluate, cost, explain, predict, eda, plotting)
models/ (model, classifier, metadata.json)  api/main.py  dashboard/app.py  reports/figures/  tests/  scripts/
```
(The repository root is the project root, i.e. what the brief called `pm-turbofan/`.)

## 7. Decisions on ambiguous points
- **Operating settings dropped**: FD001 has one regime; they only carry noise.
- **`cycle` is a feature** (time in service is known at inference and is the top SHAP feature). It helps on FD001 but can reflect dataset structure — see limitations.
- **Test metrics vs raw RUL** (max 145) although models are trained on RUL clipped at 125; clipped-RUL RMSEs are also in `metadata.json`.
- **Cost simulation uses training engines + out-of-fold predictions** because test engines are truncated before failure, so their full cost outcome is unknowable. Single life per engine (serviced = as good as new).
- **Optional LSTM/1D-CNN skipped** (no deep-learning dependency; tree models already reach competitive accuracy).
- Linear Regression is plain OLS on all 183 features (scaled), as the specified baseline — no regularisation.

## 8. Limitations & next steps
- Costs are illustrative; real values (and a downtime model) would change the optimal threshold. Thresholds/intervals were optimised in-sample.
- FD001 is simulated, single operating condition and single fault mode; real fleets have regime changes, missing data and sensor drift. FD002–FD004 would test generalisation.
- 100 test engines ⇒ wide uncertainty on test metrics; CV fold std is ~0.5–0.8 RMSE. No confidence/prediction intervals yet (next: quantile regression or conformal intervals).
- Next: sequence models (LSTM/TCN), survival/hazard formulation, drift monitoring, MLflow tracking, retraining pipeline, CI for tests.
