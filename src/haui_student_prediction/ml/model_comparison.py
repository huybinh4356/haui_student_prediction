from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from haui_student_prediction.features.feature_builder import FeatureBuilder
from haui_student_prediction.features.feature_contract import FeatureContract
from haui_student_prediction.ml.data_splitting import (
    make_regression_stratify_bins,
    split_train_test,
)
from haui_student_prediction.ml.ensemble_regressor import (
    WeightedEnsembleRegressor,
    find_optimal_blend_weight,
)
from haui_student_prediction.ml.preprocessing import (
    ENGINEERED_FEATURE_SOURCES,
    build_enhanced_preprocessing_pipeline,
    build_preprocessing_pipeline,
)

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    model_metrics: pd.DataFrame
    cross_validation_results: pd.DataFrame
    test_predictions: pd.DataFrame
    residual_analysis: pd.DataFrame
    feature_importance: pd.DataFrame
    best_model_name: str
    acceptance_status: str


def _build_candidate_pipelines(
    contract: FeatureContract,
    random_state: int = 42,
    *,
    use_feature_engineering: bool = False,
) -> dict[str, Pipeline]:
    """Construct Scikit-Learn pipelines tailored to each algorithm's requirements."""
    linear_preprocessor = build_preprocessing_pipeline(
        contract.numerical_features,
        contract.categorical_features,
        scale_numeric=True,
    )
    linear_preprocessor.sparse_threshold = 0.0

    tree_preprocessor = build_enhanced_preprocessing_pipeline(
        contract.numerical_features,
        contract.categorical_features,
        scale_numeric=False,
        use_feature_engineering=use_feature_engineering,
    )

    return {
        "Baseline (Mean)": Pipeline([
            ("preprocessor", linear_preprocessor),
            ("regressor", DummyRegressor(strategy="mean")),
        ]),
        "Ridge": Pipeline([
            ("preprocessor", linear_preprocessor),
            ("regressor", RidgeCV(alphas=np.logspace(-3, 3, 20))),
        ]),
        "Lasso": Pipeline([
            ("preprocessor", linear_preprocessor),
            ("regressor", LassoCV(alphas=np.logspace(-4, 2, 20), random_state=random_state, max_iter=5000)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("regressor", XGBRegressor(
                objective="reg:squarederror",
                n_estimators=500,
                learning_rate=0.04,
                max_depth=5,
                min_child_weight=2,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.02,
                reg_lambda=1.2,
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
                eval_metric="rmse",
            )),
        ]),
        "CatBoost": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("regressor", CatBoostRegressor(
                iterations=600,
                learning_rate=0.045,
                depth=5,
                loss_function="RMSE",
                l2_leaf_reg=2.0,
                random_seed=random_state,
                thread_count=-1,
                verbose=False,
                allow_writing_files=False,
            )),
        ]),
    }


def _extract_feature_names_safe(prep) -> list[str]:
    if hasattr(prep, "get_feature_names_out"):
        try:
            return list(prep.get_feature_names_out())
        except Exception:
            pass
    if hasattr(prep, "named_steps") and "columns" in prep.named_steps:
        return list(prep.named_steps["columns"].get_feature_names_out())
    return []


def run_model_benchmark(
    dataframe: pd.DataFrame,
    contract: FeatureContract,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    sample_id_col: str | None = "student_id",
    use_feature_engineering: bool = True,
    include_ensemble: bool = True,
) -> BenchmarkResult:
    """Benchmark multiple algorithms using stratified/group splitting and CV selection (zero test leakage)."""
    contract.validate()
    target_col = contract.target_column

    train_data, test_data = split_train_test(
        dataframe,
        test_size=test_size,
        random_state=random_state,
        target_column=target_col,
        stratify_bins=5,
    )

    builder = FeatureBuilder(contract)
    X_train = builder.extract_features(train_data, is_training=True)
    y_train = train_data[target_col].to_numpy(dtype=float)
    X_test = builder.extract_features(test_data, is_training=False)
    y_test = test_data[target_col].to_numpy(dtype=float)

    test_ids = (
        test_data[sample_id_col].astype(str).tolist()
        if sample_id_col and sample_id_col in test_data.columns
        else [f"SAMP_{i:04d}" for i in range(len(test_data))]
    )

    actual_std_test = float(np.std(y_test))
    actual_std_train = float(np.std(y_train))

    # Leakage-safe CV splitter: GroupKFold if student_id repeats, else StratifiedKFold(binned) or KFold
    folds = None
    if sample_id_col and sample_id_col in train_data.columns:
        norm_ids = train_data[sample_id_col].astype("string").str.strip().str.casefold()
        if norm_ids.notna().all() and norm_ids.ne("").all() and norm_ids.duplicated().any():
            n_groups = int(norm_ids.nunique())
            gkf = GroupKFold(n_splits=min(cv_folds, max(2, n_groups)))
            folds = list(gkf.split(X_train, y_train, groups=norm_ids.to_numpy()))

    if folds is None:
        bins = make_regression_stratify_bins(y_train, n_bins=5, min_per_bin=cv_folds)
        if bins is not None:
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            folds = list(skf.split(X_train, bins))
        else:
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            folds = list(kf.split(X_train, y_train))

    pipelines = _build_candidate_pipelines(
        contract, random_state=random_state, use_feature_engineering=use_feature_engineering
    )

    metrics_rows = []
    cv_detail_rows = []
    test_pred_dict: dict[str, object] = {
        "sample_id": test_ids,
        "actual_final_exam_score": y_test,
    }
    residual_rows = []
    importance_records = []
    oof_store: dict[str, np.ndarray] = {}

    baseline_cv_mae = float("nan")
    baseline_test_mae = float("nan")

    for model_name, pipeline in pipelines.items():
        start_time = perf_counter()

        oof_preds = np.empty(len(y_train), dtype=float)
        fold_maes = []
        fold_rmses = []

        for fold_idx, (fit_idx, val_idx) in enumerate(folds, 1):
            fold_pipe = _build_candidate_pipelines(
                contract, random_state=random_state, use_feature_engineering=use_feature_engineering
            )[model_name]
            fold_pipe.fit(X_train.iloc[fit_idx], y_train[fit_idx])
            val_preds = np.asarray(fold_pipe.predict(X_train.iloc[val_idx]), dtype=float).reshape(-1)
            oof_preds[val_idx] = val_preds

            f_mae = float(mean_absolute_error(y_train[val_idx], val_preds))
            f_rmse = float(np.sqrt(mean_squared_error(y_train[val_idx], val_preds)))
            fold_maes.append(f_mae)
            fold_rmses.append(f_rmse)

            cv_detail_rows.append({
                "model_name": model_name,
                "fold": fold_idx,
                "val_mae": f_mae,
                "val_rmse": f_rmse,
            })

        oof_store[model_name] = oof_preds
        cv_mae_mean = float(np.mean(fold_maes))
        cv_mae_std = float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0
        cv_rmse_mean = float(np.mean(fold_rmses))
        cv_r2 = float(r2_score(y_train, oof_preds))
        oof_std = float(np.std(oof_preds))
        cv_spread_ratio = oof_std / actual_std_train if actual_std_train > 1e-12 else 0.0

        pipeline.fit(X_train, y_train)
        elapsed_time = perf_counter() - start_time

        test_preds = np.asarray(pipeline.predict(X_test), dtype=float).reshape(-1)
        test_mae = float(mean_absolute_error(y_test, test_preds))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
        test_r2 = float(r2_score(y_test, test_preds))
        pred_std = float(np.std(test_preds))
        pred_mean = float(np.mean(test_preds))
        spread_ratio = pred_std / actual_std_test if actual_std_test > 1e-12 else 0.0

        if model_name == "Baseline (Mean)":
            baseline_cv_mae = cv_mae_mean
            baseline_test_mae = test_mae

        beats_baseline = bool(cv_mae_mean <= baseline_cv_mae) if not np.isnan(baseline_cv_mae) else False

        metrics_rows.append({
            "model_name": model_name,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "test_r2": test_r2,
            "cv_mae_mean": cv_mae_mean,
            "cv_mae_std": cv_mae_std,
            "cv_rmse_mean": cv_rmse_mean,
            "cv_r2": cv_r2,
            "pred_mean": pred_mean,
            "pred_std": pred_std,
            "actual_std": actual_std_test,
            "spread_ratio": spread_ratio,
            "cv_spread_ratio": cv_spread_ratio,
            "beats_baseline": beats_baseline,
            "fit_seconds": round(elapsed_time, 2),
        })

        test_pred_dict[f"pred__{model_name}"] = test_preds

        residuals = y_test - test_preds
        abs_errors = np.abs(residuals)
        for sid, act, prd, res, abe in zip(test_ids, y_test, test_preds, residuals, abs_errors):
            residual_rows.append({
                "sample_id": sid,
                "model_name": model_name,
                "actual_score": act,
                "predicted_score": round(prd, 3),
                "residual": round(res, 3),
                "absolute_error": round(abe, 3),
            })

        prep = pipeline.named_steps["preprocessor"]
        reg = pipeline.named_steps["regressor"]
        raw_feature_names = _extract_feature_names_safe(prep)
        source_features = contract.get_all_features()
        ordered_sources = sorted(source_features, key=len, reverse=True)
        source_set = set(source_features)

        if hasattr(reg, "coef_"):
            raw_weights = np.abs(reg.coef_)
        elif hasattr(reg, "feature_importances_"):
            raw_weights = reg.feature_importances_
        else:
            raw_weights = np.zeros(len(raw_feature_names))

        source_weights = {feat: 0.0 for feat in source_features}
        for pos, tname in enumerate(raw_feature_names):
            s_name = tname.split("__", 1)[-1]
            if s_name in ENGINEERED_FEATURE_SOURCES:
                parents = [p for p in ENGINEERED_FEATURE_SOURCES[s_name] if p in source_set]
                if parents:
                    for p in parents:
                        source_weights[p] += float(raw_weights[pos]) / len(parents)
                    continue
            matched = next((s for s in ordered_sources if s_name == s or s_name.startswith(s + "_")), None)
            if matched:
                source_weights[matched] += float(raw_weights[pos])

        total_w = sum(source_weights.values())
        for feat, val in source_weights.items():
            importance_records.append({
                "model_name": model_name,
                "feature": feat,
                "importance_weight": val,
                "importance_percentage": round((val / total_w * 100.0) if total_w > 0 else 0.0, 2),
            })

    # Optional 7th model: OOF-calibrated Ensemble (XGBoost + CatBoost)
    if include_ensemble and "XGBoost" in oof_store and "CatBoost" in oof_store:
        start_ens = perf_counter()
        w_xgb = find_optimal_blend_weight(y_train, oof_store["XGBoost"], oof_store["CatBoost"])
        oof_ens = w_xgb * oof_store["XGBoost"] + (1.0 - w_xgb) * oof_store["CatBoost"]
        ens_name = "Ensemble (XGB+CatBoost)"
        f_maes, f_rmses = [], []
        for fold_idx, (_, val_idx) in enumerate(folds, 1):
            fm = float(mean_absolute_error(y_train[val_idx], oof_ens[val_idx]))
            fr = float(np.sqrt(mean_squared_error(y_train[val_idx], oof_ens[val_idx])))
            f_maes.append(fm)
            f_rmses.append(fr)
            cv_detail_rows.append({"model_name": ens_name, "fold": fold_idx, "val_mae": fm, "val_rmse": fr})

        ens_pipe = Pipeline([
            ("preprocessor", build_enhanced_preprocessing_pipeline(
                contract.numerical_features, contract.categorical_features,
                scale_numeric=False, use_feature_engineering=use_feature_engineering,
            )),
            ("regressor", WeightedEnsembleRegressor(
                xgb_params={
                    "n_estimators": 500, "learning_rate": 0.04, "max_depth": 5,
                    "min_child_weight": 2, "subsample": 0.85, "colsample_bytree": 0.85,
                    "reg_alpha": 0.02, "reg_lambda": 1.2,
                },
                cat_params={"iterations": 600, "learning_rate": 0.045, "depth": 5, "l2_leaf_reg": 2.0},
                weight_xgb=w_xgb,
                early_stopping_rounds=0,
                random_state=random_state,
            )),
        ])
        ens_pipe.fit(X_train, y_train)
        ens_preds = np.asarray(ens_pipe.predict(X_test), dtype=float).reshape(-1)
        ens_time = perf_counter() - start_ens

        cv_mae_m = float(np.mean(f_maes))
        metrics_rows.append({
            "model_name": ens_name,
            "test_mae": float(mean_absolute_error(y_test, ens_preds)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, ens_preds))),
            "test_r2": float(r2_score(y_test, ens_preds)),
            "cv_mae_mean": cv_mae_m,
            "cv_mae_std": float(np.std(f_maes, ddof=1)) if len(f_maes) > 1 else 0.0,
            "cv_rmse_mean": float(np.mean(f_rmses)),
            "cv_r2": float(r2_score(y_train, oof_ens)),
            "pred_mean": float(np.mean(ens_preds)),
            "pred_std": float(np.std(ens_preds)),
            "actual_std": actual_std_test,
            "spread_ratio": float(np.std(ens_preds) / actual_std_test) if actual_std_test > 1e-12 else 0.0,
            "cv_spread_ratio": float(np.std(oof_ens) / actual_std_train) if actual_std_train > 1e-12 else 0.0,
            "beats_baseline": bool(cv_mae_m <= baseline_cv_mae) if not np.isnan(baseline_cv_mae) else False,
            "fit_seconds": round(ens_time, 2),
        })
        test_pred_dict[f"pred__{ens_name}"] = ens_preds
        residuals = y_test - ens_preds
        for sid, act, prd, res, abe in zip(test_ids, y_test, ens_preds, residuals, np.abs(residuals)):
            residual_rows.append({
                "sample_id": sid, "model_name": ens_name, "actual_score": act,
                "predicted_score": round(prd, 3), "residual": round(res, 3), "absolute_error": round(abe, 3),
            })

    metrics_df = pd.DataFrame(metrics_rows)
    cv_df = pd.DataFrame(cv_detail_rows)
    test_pred_df = pd.DataFrame(test_pred_dict)
    residual_df = pd.DataFrame(residual_rows)
    importance_df = pd.DataFrame(importance_records)

    # Select best model strictly by CV MAE (zero Test-set selection leakage)
    non_baseline = metrics_df[metrics_df["model_name"] != "Baseline (Mean)"]
    qualified = non_baseline[
        (non_baseline["cv_mae_mean"] < baseline_cv_mae) & (non_baseline["cv_r2"] > 0.0)
    ]

    if qualified.empty:
        best_model_name = "None"
        acceptance_status = "NO_ACCEPTABLE_MODEL (Không có mô hình nào vượt baseline trên CV)"
    else:
        best_row = qualified.sort_values(
            by=["cv_mae_mean", "cv_spread_ratio"], ascending=[True, False]
        ).iloc[0]
        best_model_name = str(best_row["model_name"])
        acceptance_status = (
            f"ACCEPTED (Chọn theo CV MAE: {best_model_name} | "
            f"CV MAE = {best_row['cv_mae_mean']:.4f}, Test MAE = {best_row['test_mae']:.4f}, "
            f"Test R² = {best_row['test_r2']:.4f})"
        )

    return BenchmarkResult(
        model_metrics=metrics_df,
        cross_validation_results=cv_df,
        test_predictions=test_pred_df,
        residual_analysis=residual_df,
        feature_importance=importance_df,
        best_model_name=best_model_name,
        acceptance_status=acceptance_status,
    )


def run_ablation_study(
    dataframe: pd.DataFrame,
    contract: FeatureContract,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Measure holdout Test MAE/RMSE/R² when dropping meaningful feature groups."""
    target_col = contract.target_column
    train_df, test_df = split_train_test(
        dataframe, test_size=test_size, random_state=random_state,
        target_column=target_col, stratify_bins=5,
    )
    y_train = train_df[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)
    num_cols = list(contract.numerical_features)
    cat_cols = list(contract.categorical_features)

    scenarios = [
        ("Đầy đủ đặc trưng", num_cols, cat_cols),
        ("Chỉ biến số (bỏ phân loại)", num_cols, []),
        ("Bỏ nhóm khảo sát", [c for c in num_cols if c not in ("stress_score", "motivation_score", "interaction_score")], cat_cols),
        ("Bỏ Điểm TX2", [c for c in num_cols if c != "tx2_score"], cat_cols),
        ("Chỉ điểm quá trình", [c for c in ("tx1_score", "tx2_score", "midterm_score") if c in num_cols], []),
        ("Bỏ điểm quá trình", [c for c in num_cols if c not in ("tx1_score", "tx2_score", "midterm_score")], cat_cols),
    ]

    rows = []
    for label, nc, cc in scenarios:
        if not nc and not cc:
            continue
        c_ab = FeatureContract(numerical_features=nc, categorical_features=cc, target_column=target_col)
        b_ab = FeatureBuilder(c_ab)
        pipe = _build_candidate_pipelines(c_ab, random_state=random_state, use_feature_engineering=False)["XGBoost"]
        pipe.fit(b_ab.extract_features(train_df, is_training=True), y_train)
        pred = np.asarray(pipe.predict(b_ab.extract_features(test_df, is_training=False)), dtype=float)
        rows.append({
            "Kịch bản đặc trưng": label,
            "Số biến": len(nc) + len(cc),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "test_r2": float(r2_score(y_test, pred)),
        })
    return pd.DataFrame(rows)


def run_lasso_sensitivity_analysis(
    dataframe: pd.DataFrame,
    contract: FeatureContract,
    alphas: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1, 1.0),
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Evaluate Lasso sensitivity across fixed alpha values on the same Train/Test split."""
    target_col = contract.target_column
    train_df, test_df = split_train_test(
        dataframe, test_size=test_size, random_state=random_state,
        target_column=target_col, stratify_bins=5,
    )
    builder = FeatureBuilder(contract)
    X_train = builder.extract_features(train_df, is_training=True)
    y_train = train_df[target_col].to_numpy(dtype=float)
    X_test = builder.extract_features(test_df, is_training=False)
    y_test = test_df[target_col].to_numpy(dtype=float)

    tracked = [
        f"num__{c}" for c in ("tx2_score", "absence_percentage", "tx1_score", "motivation_score", "midterm_score")
        if c in contract.numerical_features
    ]
    coef_paths: dict[str, list[float]] = {k: [] for k in tracked}
    summary_rows = []

    for alpha in alphas:
        prep = build_preprocessing_pipeline(
            contract.numerical_features, contract.categorical_features, scale_numeric=True
        )
        prep.sparse_threshold = 0.0
        pipe = Pipeline([("preprocessor", prep), ("regressor", Lasso(alpha=alpha, max_iter=20000))])
        pipe.fit(X_train, y_train)
        pred = np.asarray(pipe.predict(X_test), dtype=float)
        coefs = pipe.named_steps["regressor"].coef_
        fnames = list(pipe.named_steps["preprocessor"].get_feature_names_out())
        cmap = dict(zip(fnames, coefs))
        for k in tracked:
            coef_paths[k].append(float(cmap.get(k, 0.0)))
        summary_rows.append({
            "alpha": float(alpha),
            "nonzero_count": int(np.sum(np.abs(coefs) > 1e-12)),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_r2": float(r2_score(y_test, pred)),
        })

    return pd.DataFrame(summary_rows), coef_paths
