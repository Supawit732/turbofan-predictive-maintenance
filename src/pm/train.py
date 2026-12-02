"""Training pipeline: CV (GroupKFold by unit) → light tuning → official test evaluation → SHAP → save.

Run with ``python -m pm.train``.
"""
from __future__ import annotations

import json
import platform
import random
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, cost, data, evaluate, explain, labels
from .features import build_features, feature_names

SEED = config.RANDOM_SEED
XGB_GRID: list[dict[str, Any]] = [  # "light" tuning, scored by GroupKFold CV RMSE
    {"max_depth": 3, "n_estimators": 300, "learning_rate": 0.05, "min_child_weight": 5},
    {"max_depth": 4, "n_estimators": 400, "learning_rate": 0.05, "min_child_weight": 5},
    {"max_depth": 6, "n_estimators": 300, "learning_rate": 0.05, "min_child_weight": 10},
    {"max_depth": 4, "n_estimators": 600, "learning_rate": 0.03, "min_child_weight": 20},
]


def make_xgb(**params: Any) -> xgb.XGBRegressor:
    """XGBoost regressor with the project's fixed defaults."""
    base = dict(subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist", n_jobs=4, random_state=SEED)
    return xgb.XGBRegressor(**{**base, **params})


def make_models() -> dict[str, Any]:
    """Models in the required order (plus a trivial mean predictor for reference)."""
    return {
        "Mean predictor": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),  # scaler fit per training fold
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=4, random_state=SEED),
    }


def cross_val_oof(model_fn: Any, x: pd.DataFrame, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold predictions (clipped) and per-fold RMSE. ``model_fn`` returns a fresh estimator."""
    oof = np.zeros(len(y))
    fold_rmse = []
    for tr, va in splits:
        m = model_fn()
        m.fit(x.iloc[tr], y[tr])
        oof[va] = np.clip(m.predict(x.iloc[va]), 0, config.RUL_CLIP)
        fold_rmse.append(evaluate.rmse(y[va], oof[va]))
    return oof, fold_rmse


def last_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Last observed cycle of each unit."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1)


def run() -> dict[str, Any]:
    """Execute the whole Phase-2 pipeline and write artifacts. Returns the metadata dict."""
    np.random.seed(SEED)
    random.seed(SEED)
    config.ensure_dirs()
    label = config.alert_label_name()

    # ---------------------------------------------------------------- data & features
    train = labels.add_alert_label(labels.add_rul(data.load_train()))
    test = data.load_test()
    rul_test_raw = data.load_test_rul()
    base_cols = data.model_input_columns(train)
    x_train = build_features(train, base_cols)
    x_test = build_features(test, base_cols)
    names = list(x_train.columns)
    assert names == feature_names(base_cols)
    y = train["rul"].to_numpy(float)
    y_alert = train[label].to_numpy(int)
    splits = data.group_kfold_splits(train)
    print(f"features: {len(names)} | train rows {len(train)} | folds {len(splits)} (GroupKFold by unit)")

    test_last = last_rows(test).set_index("unit")
    x_test_last = x_test.loc[last_rows(test).index]
    y_test_raw = rul_test_raw.loc[test_last.index].to_numpy(float)
    y_test_clip = np.minimum(y_test_raw, config.RUL_CLIP)
    y_test_alert = (y_test_raw <= config.ALERT_HORIZON).astype(int)

    # --------------------------------------------------------------- tune XGB lightly
    grid_scores = []
    for p in XGB_GRID:
        _, fr = cross_val_oof(lambda p=p: make_xgb(**p), x_train, y, splits)
        grid_scores.append({"params": p, "cv_rmse": float(np.mean(fr))})
        print("  xgb", p, "->", round(np.mean(fr), 3))
    best_params = min(grid_scores, key=lambda r: r["cv_rmse"])["params"]
    models = make_models()
    model_fns: dict[str, Any] = {k: (lambda k=k: make_models()[k]) for k in models}
    model_fns["XGBoost"] = lambda: make_xgb(**best_params)

    # ------------------------------------------------ CV + official test evaluation
    results: dict[str, dict[str, float]] = {}
    oof_preds: dict[str, np.ndarray] = {}
    final_models: dict[str, Any] = {}
    test_preds: dict[str, np.ndarray] = {}
    for name, fn in model_fns.items():
        oof, fold_rmse = cross_val_oof(fn, x_train, y, splits)
        oof_preds[name] = oof
        m = fn().fit(x_train, y)
        final_models[name] = m
        p = np.clip(m.predict(x_test_last), 0, config.RUL_CLIP)
        test_preds[name] = p
        rm = evaluate.regression_metrics(y_test_raw, p)
        results[name] = {
            "cv_rmse": evaluate.rmse(y, oof),
            "cv_rmse_fold_std": float(np.std(fold_rmse)),
            "cv_mae": evaluate.mae(y, oof),
            "test_rmse": rm["rmse"],
            "test_mae": rm["mae"],
            "test_nasa_score": rm["nasa_score"],
            "test_rmse_vs_clipped_rul": evaluate.rmse(y_test_clip, p),
        }
        print(f"{name:18s} CV RMSE {results[name]['cv_rmse']:.2f} | test RMSE {rm['rmse']:.2f} MAE {rm['mae']:.2f} NASA {rm['nasa_score']:.0f}")

    best_name = min((k for k in results if k != "Mean predictor"), key=lambda k: results[k]["cv_rmse"])  # chosen on CV only
    best_model = final_models[best_name]
    print("best model (by CV RMSE):", best_name)

    # ------------------------------------------------------------- alert classifier
    pos_w = float((y_alert == 0).sum() / max(1, (y_alert == 1).sum()))
    clf_fns = {
        "Logistic Regression": lambda: Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))]),
        "XGBoost classifier": lambda: xgb.XGBClassifier(
            max_depth=4, n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
            scale_pos_weight=pos_w, tree_method="hist", n_jobs=4, random_state=SEED,
        ),
    }
    clf_oof: dict[str, np.ndarray] = {}
    for name, fn in clf_fns.items():
        oof = np.zeros(len(y))
        for tr, va in splits:
            oof[va] = fn().fit(x_train.iloc[tr], y_alert[tr]).predict_proba(x_train.iloc[va])[:, 1]
        clf_oof[name] = oof
    best_clf_name = "XGBoost classifier"
    clf = clf_fns[best_clf_name]().fit(x_train, y_alert)
    clf_threshold = evaluate.best_f1_threshold(y_alert, clf_oof[best_clf_name])  # tuned on OOF only
    reg_oof_alert = (oof_preds[best_name] <= config.ALERT_HORIZON).astype(int)

    class_results: dict[str, dict[str, Any]] = {}
    clf_oof_f1 = evaluate.classification_metrics(y_alert, (clf_oof[best_clf_name] >= clf_threshold).astype(int))["f1"]
    reg_oof_f1 = evaluate.classification_metrics(y_alert, reg_oof_alert)["f1"]
    class_results[f"Regressor ({best_name}) RUL ≤ {config.ALERT_HORIZON}"] = evaluate.classification_metrics(
        y_test_alert, (test_preds[best_name] <= config.ALERT_HORIZON).astype(int)
    ) | {"oof_f1": reg_oof_f1}
    lr_p = clf_fns["Logistic Regression"]().fit(x_train, y_alert).predict_proba(x_test_last)[:, 1]
    class_results["Logistic Regression (p ≥ 0.5)"] = evaluate.classification_metrics(y_test_alert, (lr_p >= 0.5).astype(int))
    clf_test_p = clf.predict_proba(x_test_last)[:, 1]
    class_results[f"{best_clf_name} (p ≥ {clf_threshold:.2f})"] = evaluate.classification_metrics(
        y_test_alert, (clf_test_p >= clf_threshold).astype(int)
    ) | {"oof_f1": clf_oof_f1}
    for k, v in class_results.items():
        print(f"{k:45s} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f}  CM {v['confusion_matrix']}")
    # production alert rule: whichever has the better OUT-OF-FOLD F1 (test set not consulted)
    alert_rule = (
        {"type": "classifier", "threshold": clf_threshold} if clf_oof_f1 >= reg_oof_f1 else {"type": "regressor", "threshold": float(config.ALERT_HORIZON)}
    )
    chosen_key = [k for k in class_results if k.startswith(best_clf_name if alert_rule["type"] == "classifier" else "Regressor")][0]

    # ----------------------------------------------------------------------- figures
    evaluate.plot_pred_vs_true(y_test_raw, {k: test_preds[k] for k in ("Linear Regression", "Random Forest", "XGBoost")})
    evaluate.plot_confusion_matrix(class_results[chosen_key]["confusion_matrix"], f"Alert rule on test set\n({chosen_key.split(' (p')[0]})")
    rng = np.random.default_rng(SEED)
    sample = x_train.iloc[rng.choice(len(x_train), 1500, replace=False)]
    explain.plot_global_importance(best_model, sample)
    ex_unit = int(test_last.index[np.argmin(y_test_raw)])  # a unit close to failure
    row = x_test_last.loc[[last_rows(test).index[list(test_last.index).index(ex_unit)]]]
    explain.plot_unit_explanation(
        best_model, row, f"Test unit {ex_unit}: why predicted RUL = {float(np.clip(best_model.predict(row)[0], 0, config.RUL_CLIP)):.0f} (true {y_test_raw[list(test_last.index).index(ex_unit)]:.0f})"
    )
    _plot_oof_trajectory(train, oof_preds[best_name], best_name)

    # ------------------------------------------------------------ artifacts to disk
    oof_df = train[["unit", "cycle", "rul_raw", "rul"]].copy()
    oof_df["pred_rul"] = oof_preds[best_name]
    oof_df["alert_proba"] = clf_oof[best_clf_name]
    oof_df.to_csv(config.REPORTS_DIR / config.OOF_PREDICTIONS_FILE, index=False, float_format="%.4f")
    tp = test[["unit", "cycle"]].copy()
    tp["pred_rul"] = np.clip(best_model.predict(x_test), 0, config.RUL_CLIP)
    tp["alert_proba"] = clf.predict_proba(x_test)[:, 1]
    tp.to_csv(config.REPORTS_DIR / config.TEST_PREDICTIONS_FILE, index=False, float_format="%.4f")

    joblib.dump(best_model, config.MODELS_DIR / config.MODEL_FILE, compress=3)
    joblib.dump(clf, config.MODELS_DIR / config.CLASSIFIER_FILE, compress=3)
    meta: dict[str, Any] = {
        "best_model": best_name,
        "train_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "features": names,
        "base_columns": base_cols,
        "dropped_sensors": [c for c in config.SENSOR_COLS if c not in base_cols],
        "rolling_windows": list(config.ROLLING_WINDOWS),
        "slope_windows": list(config.SLOPE_WINDOWS),
        "include_cycle": config.INCLUDE_CYCLE_FEATURE,
        "rul_clip": config.RUL_CLIP,
        "alert_horizon": config.ALERT_HORIZON,
        "alert_rule": alert_rule,
        "xgb_params": best_params,
        "xgb_grid_cv_rmse": grid_scores,
        "regression_results": results,
        "classification_results": class_results,
        "business": cost.run_business_analysis(oof_df),
        "n_train_units": int(train["unit"].nunique()),
        "n_test_units": int(test["unit"].nunique()),
        "n_cv_folds": len(splits),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (config.MODELS_DIR / config.METADATA_FILE).write_text(json.dumps(meta, indent=2))
    print("saved model + metadata ->", config.MODELS_DIR)
    return meta


def _plot_oof_trajectory(train: pd.DataFrame, oof: np.ndarray, name: str) -> None:
    """Out-of-fold predicted vs true RUL over time for a few units."""
    import matplotlib.pyplot as plt

    from .plotting import MUTED, PALETTE, apply_style

    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, u in zip(axes, (1, 25, 60, 90)):
        m = (train["unit"] == u).to_numpy()
        ax.plot(train.loc[m, "cycle"], train.loc[m, "rul"], color=MUTED, ls="--", label="true (clipped)")
        ax.plot(train.loc[m, "cycle"], oof[m], color=PALETTE[0], label="out-of-fold prediction")
        ax.set(title=f"unit {u}", xlabel="cycle")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend()
    fig.suptitle(f"{name}: out-of-fold RUL prediction over each engine's life", y=1.03)
    fig.savefig(config.FIGURES_DIR / "14_cv_oof_trajectory.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
