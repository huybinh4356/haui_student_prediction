from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from haui_student_prediction.features.feature_builder import FeatureBuilder
from haui_student_prediction.features.feature_contract import FeatureContract
from haui_student_prediction.ml.accuracy_evaluator import (
    AccuracyEvaluationResult,
    compute_all_accuracy_metrics,
)
from haui_student_prediction.ml.data_splitting import make_regression_stratify_bins
from haui_student_prediction.ml.ensemble_regressor import (
    WeightedEnsembleRegressor,
    find_optimal_blend_weight,
)
from haui_student_prediction.ml.model_explainability import tree_feature_contributions
from haui_student_prediction.ml.model_registry import ACTIVE_MODEL_VERSION
from haui_student_prediction.ml.preprocessing import (
    build_enhanced_preprocessing_pipeline,
    build_preprocessing_pipeline,
)
from haui_student_prediction.ml.train_regressor import ModelMetrics


XGBOOST_MODEL_VERSION = ACTIVE_MODEL_VERSION

CANDIDATE_CONFIGS = {
    "flexible_deep": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    "flexible_mid": {
        "n_estimators": 400,
        "learning_rate": 0.08,
        "max_depth": 5,
        "min_child_weight": 2,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    "balanced_v2": {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 4,
        "min_child_weight": 1,
        "gamma": 0.0,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
    },
    "deep_low_lr": {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.01,
        "reg_lambda": 1.5,
    },
    "moderate_depth4": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 2,
        "gamma": 0.05,
        "reg_alpha": 0.05,
        "reg_lambda": 2.0,
    },
    "moderate_depth5": {
        "n_estimators": 350,
        "learning_rate": 0.06,
        "max_depth": 5,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
    },
    "conservative": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 3.0,
    },
    "conservative_shallow": {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "max_depth": 2,
        "min_child_weight": 5,
        "gamma": 0.2,
        "reg_alpha": 0.1,
        "reg_lambda": 5.0,
    },
}

ENHANCED_XGB_CONFIGS = {
    "xgb_enhanced_d4": {
        "n_estimators": 800,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 1,
        "gamma": 0.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.005,
        "reg_lambda": 1.0,
        "n_jobs": -1,
    },
    "xgb_enhanced_d5": {
        "n_estimators": 800,
        "learning_rate": 0.035,
        "max_depth": 5,
        "min_child_weight": 2,
        "gamma": 0.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.01,
        "reg_lambda": 1.2,
        "n_jobs": -1,
    },
    "xgb_enhanced_d3": {
        "n_estimators": 800,
        "learning_rate": 0.045,
        "max_depth": 3,
        "min_child_weight": 2,
        "gamma": 0.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.02,
        "reg_lambda": 1.5,
        "n_jobs": -1,
    },
}

ENHANCED_CATBOOST_CONFIGS = {
    "catboost_d5": {
        "iterations": 900,
        "learning_rate": 0.045,
        "depth": 5,
        "loss_function": "RMSE",
        "l2_leaf_reg": 2.0,
        "random_seed": 42,
        "thread_count": -1,
        "verbose": False,
        "allow_writing_files": False,
    },
    "catboost_d6": {
        "iterations": 900,
        "learning_rate": 0.04,
        "depth": 6,
        "loss_function": "RMSE",
        "l2_leaf_reg": 2.5,
        "random_seed": 42,
        "thread_count": -1,
        "verbose": False,
        "allow_writing_files": False,
    },
}


def _new_pipeline(
    contract: FeatureContract,
    model_parameters: dict | None = None,
    *,
    use_feature_engineering: bool = False,
) -> Pipeline:
    if use_feature_engineering:
        preprocessor = build_enhanced_preprocessing_pipeline(
            contract.numerical_features,
            contract.categorical_features,
            scale_numeric=False,
            use_feature_engineering=True,
        )
    else:
        preprocessor = build_preprocessing_pipeline(
            contract.numerical_features,
            contract.categorical_features,
        )
    parameters = {
        "objective": "reg:squarederror",
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": 1,
        "tree_method": "hist",
        "eval_metric": "rmse",
    }
    parameters.update(model_parameters or {})
    regressor = XGBRegressor(**parameters)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def _new_catboost_pipeline(
    contract: FeatureContract,
    cat_parameters: dict | None = None,
    *,
    use_feature_engineering: bool = True,
) -> Pipeline:
    preprocessor = build_enhanced_preprocessing_pipeline(
        contract.numerical_features,
        contract.categorical_features,
        scale_numeric=False,
        use_feature_engineering=use_feature_engineering,
    )
    params = dict(ENHANCED_CATBOOST_CONFIGS["catboost_d5"])
    if cat_parameters:
        params.update(cat_parameters)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", CatBoostRegressor(**params)),
        ]
    )


def _new_ensemble_pipeline(
    contract: FeatureContract,
    xgb_params: dict,
    cat_params: dict,
    weight_xgb: float,
    *,
    use_feature_engineering: bool = True,
    early_stopping_rounds: int = 40,
) -> Pipeline:
    preprocessor = build_enhanced_preprocessing_pipeline(
        contract.numerical_features,
        contract.categorical_features,
        scale_numeric=False,
        use_feature_engineering=use_feature_engineering,
    )
    regressor = WeightedEnsembleRegressor(
        xgb_params=xgb_params,
        cat_params=cat_params,
        weight_xgb=weight_xgb,
        early_stopping_rounds=early_stopping_rounds,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def _fit_pipeline_with_early_stopping(
    pipeline: Pipeline,
    X_fit: pd.DataFrame,
    y_fit: pd.Series | np.ndarray,
    early_stopping_rounds: int = 40,
) -> Pipeline:
    """Fit a tree pipeline using an internal validation split for early stopping when data allows."""
    y_arr = np.asarray(y_fit, dtype=float).reshape(-1)
    regressor = pipeline.named_steps["regressor"]
    if (
        early_stopping_rounds <= 0
        or len(y_arr) < 80
        or isinstance(regressor, WeightedEnsembleRegressor)
    ):
        pipeline.fit(X_fit, y_arr)
        return pipeline

    X_sub, X_val, y_sub, y_val = train_test_split(
        X_fit, y_arr, test_size=0.12, random_state=42, shuffle=True
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    X_sub_t = preprocessor.fit_transform(X_sub, y_sub)
    X_val_t = preprocessor.transform(X_val)

    if isinstance(regressor, XGBRegressor):
        regressor.set_params(early_stopping_rounds=early_stopping_rounds)
        regressor.fit(X_sub_t, y_sub, eval_set=[(X_val_t, y_val)], verbose=False)
    elif isinstance(regressor, CatBoostRegressor):
        regressor.set_params(early_stopping_rounds=early_stopping_rounds)
        regressor.fit(X_sub_t, y_sub, eval_set=(X_val_t, y_val), verbose=False)
    else:
        pipeline.fit(X_fit, y_arr)
    return pipeline


def _prepare_labeled_data(
    dataframe: pd.DataFrame,
    target_column: str,
    minimum_rows: int,
    dataset_name: str,
) -> pd.DataFrame:
    if dataframe is None or dataframe.empty:
        raise ValueError(f"{dataset_name} data is empty")
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' is missing from {dataset_name} data")

    target = pd.to_numeric(dataframe[target_column], errors="coerce")
    if target.isna().all():
        raise ValueError(f"{dataset_name} target '{target_column}' is entirely NaN")
    target_values = target.to_numpy(dtype=float, na_value=np.nan)
    valid_mask = np.isfinite(target_values)
    prepared = dataframe.loc[valid_mask].copy()
    prepared[target_column] = target_values[valid_mask]

    if len(prepared) < minimum_rows:
        raise ValueError(
            f"{dataset_name} data is too small: {len(prepared)} valid target rows; "
            f"at least {minimum_rows} are required"
        )

    return prepared


def _build_cv_folds(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series | None,
    n_splits: int = 5,
    stratify: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    effective_splits = min(n_splits, max(2, len(X_train) // 2))
    has_repeated_students = False
    normalized_groups = None
    if groups is not None:
        normalized_groups = groups.astype("string").str.strip().str.casefold()
        has_repeated_students = (
            normalized_groups.notna().all()
            and normalized_groups.ne("").all()
            and normalized_groups.duplicated().any()
        )

    if has_repeated_students and normalized_groups is not None:
        unique_groups = int(normalized_groups.nunique())
        if unique_groups < 5:
            raise ValueError(
                "Dữ liệu có sinh viên xuất hiện nhiều lần nhưng chỉ có "
                f"{unique_groups} mã sinh viên duy nhất. Cần ít nhất 5 nhóm "
                "sinh viên để Cross-validation không đưa cùng sinh viên vào "
                "cả phần huấn luyện và xác thực."
            )
        group_splits = min(effective_splits, unique_groups)
        splitter = GroupKFold(n_splits=group_splits)
        folds = list(splitter.split(X_train, y_train, groups=normalized_groups.to_numpy()))
        return folds, f"GroupKFold({group_splits})" if group_splits != 5 else "GroupKFold"

    if stratify:
        bins = make_regression_stratify_bins(
            y_train.to_numpy(dtype=float),
            n_bins=5,
            min_per_bin=effective_splits,
        )
        if bins is not None:
            splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
            folds = list(splitter.split(X_train, bins))
            return folds, f"StratifiedKFold({effective_splits})"

    splitter = KFold(n_splits=effective_splits, shuffle=True, random_state=42)
    folds = list(splitter.split(X_train, y_train))
    return folds, "KFold" if effective_splits == 5 else f"KFold({effective_splits})"


def _cross_validate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    contract: FeatureContract,
    groups: pd.Series | None = None,
) -> tuple[str, dict, dict[str, float], str]:
    if len(X_train) < 10:
        raise ValueError(
            "Cần ít nhất 10 bản ghi trong tập Training để thực hiện 5-fold "
            "Cross-validation. Hãy bổ sung dữ liệu lịch sử."
        )

    folds, cv_strategy = _build_cv_folds(X_train, y_train, groups, n_splits=5, stratify=False)
    y_values = y_train.to_numpy(dtype=float)
    y_train_std = float(np.std(y_values))
    candidate_results = []

    for candidate_name, parameters in CANDIDATE_CONFIGS.items():
        oof_predictions = np.empty(len(y_values), dtype=float)
        fold_mae = []
        fold_rmse = []
        for fit_index, validation_index in folds:
            pipeline = _new_pipeline(contract, parameters)
            pipeline.fit(X_train.iloc[fit_index], y_train.iloc[fit_index])
            fold_predictions = np.asarray(
                pipeline.predict(X_train.iloc[validation_index]), dtype=float
            )
            oof_predictions[validation_index] = fold_predictions
            fold_truth = y_values[validation_index]
            fold_mae.append(float(mean_absolute_error(fold_truth, fold_predictions)))
            fold_rmse.append(float(np.sqrt(mean_squared_error(fold_truth, fold_predictions))))

        oof_std = float(np.std(oof_predictions))
        summary = {
            "cv_mae_mean": float(np.mean(fold_mae)),
            "cv_mae_std": float(np.std(fold_mae, ddof=1)),
            "cv_rmse_mean": float(np.mean(fold_rmse)),
            "cv_rmse_std": float(np.std(fold_rmse, ddof=1)),
            "cv_r2_mean": float(r2_score(y_values, oof_predictions)),
            "cv_spread_ratio": oof_std / y_train_std if y_train_std > 1e-12 else 0.0,
        }
        candidate_results.append((candidate_name, parameters, summary))

    best_mae = min(item[2]["cv_mae_mean"] for item in candidate_results)
    best_cv_r2 = max(item[2]["cv_r2_mean"] for item in candidate_results)
    if best_cv_r2 < LOW_SIGNAL_CV_R2:
        best = min(
            candidate_results,
            key=lambda item: (item[2]["cv_mae_mean"], item[2]["cv_rmse_mean"]),
        )
        return best[0], best[1], best[2], cv_strategy
    tolerance = best_mae * 1.06
    shortlisted = [item for item in candidate_results if item[2]["cv_mae_mean"] <= tolerance]
    best = max(
        shortlisted,
        key=lambda item: (item[2]["cv_spread_ratio"], -item[2]["cv_mae_mean"]),
    )
    return best[0], best[1], best[2], cv_strategy


def _summarize_feature_effects(
    contributions: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, dict[str, float]]:
    summaries = {}
    for feature in feature_names:
        values = contributions[feature].to_numpy(dtype=float)
        summaries[feature] = {
            "mean_absolute_points": float(np.mean(np.abs(values))),
            "mean_signed_points": float(np.mean(values)),
        }
    return summaries


LOW_SIGNAL_CV_R2 = 0.05
LOW_SIGNAL_CORRELATION = 0.10


def _max_abs_feature_correlation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    contract: FeatureContract,
) -> float:
    target = pd.to_numeric(y_train, errors="coerce")
    best = 0.0
    for column in contract.numerical_features:
        if column not in X_train.columns:
            continue
        values = pd.to_numeric(X_train[column], errors="coerce")
        mask = values.notna() & target.notna()
        if mask.sum() < 3 or values[mask].nunique() < 2 or target[mask].nunique() < 2:
            continue
        correlation = float(np.corrcoef(values[mask], target[mask])[0, 1])
        if np.isfinite(correlation):
            best = max(best, abs(correlation))
    return best


def _data_signal_warning(cv_r2: float, max_abs_correlation: float) -> str:
    if not np.isfinite(cv_r2) or cv_r2 >= LOW_SIGNAL_CV_R2:
        return ""
    message = (
        f"Dữ liệu lịch sử gần như không có tín hiệu dự đoán: R² cross-validation = "
        f"{cv_r2:.3f} (mô hình không giải thích được biến thiên của điểm cuối kỳ). "
    )
    if max_abs_correlation < LOW_SIGNAL_CORRELATION:
        message += (
            f"Tương quan lớn nhất giữa một biến đầu vào và điểm cuối kỳ chỉ là "
            f"{max_abs_correlation:.3f}, tức điểm cuối kỳ trong tệp gần như ngẫu nhiên "
            "so với TX1, giữa kỳ, chuyên cần, LMS... "
        )
    message += (
        "Khi đó dự đoán tốt nhất về mặt thống kê là điểm trung bình, nên kết quả sẽ dồn "
        "về một khoảng hẹp. Cần dữ liệu lịch sử thực tế (hoặc dữ liệu mô phỏng có quan hệ "
        "hợp lý giữa điểm quá trình và điểm cuối kỳ) để mô hình phân biệt được sinh viên."
    )
    return message


def _evaluate_holdout_bundle(
    evaluation_model: Pipeline,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    contract: FeatureContract,
    cv_metrics: dict[str, float],
    cv_strategy: str,
    selected_name: str,
    max_abs_correlation: float,
    signal_warning: str,
) -> tuple[ModelMetrics, AccuracyEvaluationResult, pd.DataFrame]:
    builder = FeatureBuilder(contract)
    target_column = contract.target_column
    X_train = builder.extract_features(train_data, is_training=True)
    y_train = train_data[target_column]
    X_test = builder.extract_features(test_data, is_training=False)
    y_test = test_data[target_column]

    predictions = np.asarray(evaluation_model.predict(X_test), dtype=float).reshape(-1)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = np.asarray(baseline.predict(X_test), dtype=float).reshape(-1)

    actual_values = y_test.to_numpy(dtype=float)
    actual_std = float(np.std(actual_values))
    predicted_std = float(np.std(predictions))
    spread_ratio = predicted_std / actual_std if actual_std > 1e-12 else float("nan")
    baseline_mae = float(mean_absolute_error(y_test, baseline_predictions))
    mae = float(mean_absolute_error(y_test, predictions))

    test_contributions = tree_feature_contributions(
        evaluation_model,
        X_test,
        contract.get_all_features(),
    )
    feature_effects = _summarize_feature_effects(
        test_contributions,
        contract.get_all_features(),
    )

    metrics = ModelMetrics(
        mae=mae,
        rmse=float(np.sqrt(mean_squared_error(y_test, predictions))),
        r2=float(r2_score(y_test, predictions)) if len(y_test) >= 2 else float("nan"),
        cv_mae_mean=cv_metrics["cv_mae_mean"],
        cv_mae_std=cv_metrics["cv_mae_std"],
        cv_rmse_mean=cv_metrics["cv_rmse_mean"],
        cv_rmse_std=cv_metrics["cv_rmse_std"],
        cv_r2_mean=cv_metrics["cv_r2_mean"],
        cv_spread_ratio=cv_metrics["cv_spread_ratio"],
        max_abs_feature_correlation=max_abs_correlation,
        data_signal_warning=signal_warning,
        baseline_mae=baseline_mae,
        baseline_rmse=float(np.sqrt(mean_squared_error(y_test, baseline_predictions))),
        actual_mean=float(np.mean(actual_values)),
        actual_std=actual_std,
        actual_min=float(np.min(actual_values)),
        actual_max=float(np.max(actual_values)),
        predicted_mean=float(np.mean(predictions)),
        predicted_std=predicted_std,
        predicted_min=float(np.min(predictions)),
        predicted_max=float(np.max(predictions)),
        prediction_spread_ratio=spread_ratio,
        prediction_unique_count=int(np.unique(np.round(predictions, decimals=8)).size),
        beats_baseline=bool(mae <= baseline_mae),
        selected_candidate=selected_name,
        cv_strategy=cv_strategy,
        feature_effects=feature_effects,
    )

    sample_ids = (
        test_data["student_id"].astype(str).tolist()
        if "student_id" in test_data.columns
        else None
    )
    eval_result = compute_all_accuracy_metrics(actual_values, predictions, sample_ids=sample_ids)

    holdout_df = test_data.copy().reset_index(drop=True)
    holdout_df["actual_score"] = actual_values
    holdout_df["predicted_score"] = predictions
    holdout_df["residual"] = actual_values - predictions
    holdout_df["absolute_error"] = np.abs(actual_values - predictions)
    return metrics, eval_result, holdout_df


def train_xgboost_with_holdout(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    contract: FeatureContract,
) -> tuple[Pipeline, ModelMetrics, AccuracyEvaluationResult | None, pd.DataFrame]:
    """Train standard 5-fold XGBoost and return both refit artifact and honest holdout evaluation."""
    contract.validate()
    target_column = contract.target_column
    train_data = _prepare_labeled_data(
        df_train, target_column, minimum_rows=10, dataset_name="Training"
    )
    builder = FeatureBuilder(contract)
    X_train = builder.extract_features(train_data, is_training=True)
    y_train = train_data[target_column]

    training_groups = train_data["student_id"] if "student_id" in train_data.columns else None
    selected_name, selected_parameters, cv_metrics, cv_strategy = _cross_validate_candidates(
        X_train, y_train, contract, groups=training_groups
    )
    max_abs_correlation = _max_abs_feature_correlation(X_train, y_train, contract)
    signal_warning = _data_signal_warning(cv_metrics["cv_r2_mean"], max_abs_correlation)

    evaluation_model = _new_pipeline(contract, selected_parameters)
    evaluation_model.fit(X_train, y_train)

    if df_test is None:
        raise ValueError("Test data is None")
    if df_test.empty:
        metrics = ModelMetrics(
            mae=float("nan"),
            rmse=float("nan"),
            r2=float("nan"),
            **cv_metrics,
            max_abs_feature_correlation=max_abs_correlation,
            data_signal_warning=signal_warning,
            selected_candidate=selected_name,
            cv_strategy=cv_strategy,
        )
        return evaluation_model, metrics, None, pd.DataFrame()

    test_data = _prepare_labeled_data(df_test, target_column, minimum_rows=1, dataset_name="Test")
    metrics, eval_result, holdout_df = _evaluate_holdout_bundle(
        evaluation_model=evaluation_model,
        train_data=train_data,
        test_data=test_data,
        contract=contract,
        cv_metrics=cv_metrics,
        cv_strategy=cv_strategy,
        selected_name=selected_name,
        max_abs_correlation=max_abs_correlation,
        signal_warning=signal_warning,
    )

    full_data = pd.concat([train_data, test_data], axis=0)
    final_model = _new_pipeline(contract, selected_parameters)
    final_model.fit(
        builder.extract_features(full_data, is_training=True),
        full_data[target_column],
    )
    return final_model, metrics, eval_result, holdout_df


def train_xgboost_and_evaluate(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    contract: FeatureContract,
) -> Tuple[Pipeline, ModelMetrics]:
    """Backward-compatible wrapper returning (final_model, holdout_metrics)."""
    final_model, metrics, _, _ = train_xgboost_with_holdout(df_train, df_test, contract)
    return final_model, metrics


def train_enhanced_and_evaluate(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    contract: FeatureContract,
    *,
    n_splits: int = 10,
    use_feature_engineering: bool = True,
    include_ensemble: bool = True,
) -> tuple[Pipeline, ModelMetrics, AccuracyEvaluationResult | None, pd.DataFrame]:
    """Enhanced training with 10-fold Stratified CV, Feature Engineering, Early Stopping,
    CatBoost candidates, and OOF-calibrated XGBoost+CatBoost Ensemble.

    Always evaluates honest independent holdout predictions BEFORE refitting final_model.
    """
    contract.validate()
    target_column = contract.target_column
    train_data = _prepare_labeled_data(
        df_train, target_column, minimum_rows=10, dataset_name="Training"
    )
    builder = FeatureBuilder(contract)
    X_train = builder.extract_features(train_data, is_training=True)
    y_train = train_data[target_column]
    y_values = y_train.to_numpy(dtype=float)
    y_train_std = float(np.std(y_values))

    training_groups = train_data["student_id"] if "student_id" in train_data.columns else None
    effective_splits = n_splits if len(X_train) >= n_splits * 4 else min(5, max(2, len(X_train) // 2))
    folds, cv_strategy = _build_cv_folds(
        X_train, y_train, training_groups, n_splits=effective_splits, stratify=True
    )

    def _run_cv_candidate(builder_fn) -> tuple[np.ndarray, dict[str, float]]:
        oof = np.empty(len(y_values), dtype=float)
        f_mae, f_rmse = [], []
        for fit_idx, val_idx in folds:
            pipe = builder_fn()
            _fit_pipeline_with_early_stopping(pipe, X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            preds = np.asarray(pipe.predict(X_train.iloc[val_idx]), dtype=float).reshape(-1)
            oof[val_idx] = preds
            truth = y_values[val_idx]
            f_mae.append(float(mean_absolute_error(truth, preds)))
            f_rmse.append(float(np.sqrt(mean_squared_error(truth, preds))))
        oof_std = float(np.std(oof))
        return oof, {
            "cv_mae_mean": float(np.mean(f_mae)),
            "cv_mae_std": float(np.std(f_mae, ddof=1)) if len(f_mae) > 1 else 0.0,
            "cv_rmse_mean": float(np.mean(f_rmse)),
            "cv_rmse_std": float(np.std(f_rmse, ddof=1)) if len(f_rmse) > 1 else 0.0,
            "cv_r2_mean": float(r2_score(y_values, oof)),
            "cv_spread_ratio": oof_std / y_train_std if y_train_std > 1e-12 else 0.0,
        }

    # 1. Evaluate enhanced XGBoost candidates
    xgb_candidates = []
    for name, params in ENHANCED_XGB_CONFIGS.items():
        oof, summary = _run_cv_candidate(
            lambda p=params: _new_pipeline(contract, p, use_feature_engineering=use_feature_engineering)
        )
        xgb_candidates.append((name, "xgb", params, oof, summary))
    best_xgb = min(xgb_candidates, key=lambda x: x[4]["cv_mae_mean"])

    # 2. Evaluate CatBoost candidates
    cat_candidates = []
    for name, params in ENHANCED_CATBOOST_CONFIGS.items():
        oof, summary = _run_cv_candidate(
            lambda p=params: _new_catboost_pipeline(contract, p, use_feature_engineering=use_feature_engineering)
        )
        cat_candidates.append((name, "cat", params, oof, summary))
    best_cat = min(cat_candidates, key=lambda x: x[4]["cv_mae_mean"])

    all_options = list(xgb_candidates) + list(cat_candidates)

    # 3. OOF-optimal Weighted Ensemble (XGBoost + CatBoost) — zero Test leakage
    if include_ensemble:
        w_xgb = find_optimal_blend_weight(y_values, best_xgb[3], best_cat[3])
        oof_ens = w_xgb * best_xgb[3] + (1.0 - w_xgb) * best_cat[3]
        f_mae_e, f_rmse_e = [], []
        for _, val_idx in folds:
            f_mae_e.append(float(mean_absolute_error(y_values[val_idx], oof_ens[val_idx])))
            f_rmse_e.append(float(np.sqrt(mean_squared_error(y_values[val_idx], oof_ens[val_idx]))))
        oof_std_e = float(np.std(oof_ens))
        ens_summary = {
            "cv_mae_mean": float(np.mean(f_mae_e)),
            "cv_mae_std": float(np.std(f_mae_e, ddof=1)) if len(f_mae_e) > 1 else 0.0,
            "cv_rmse_mean": float(np.mean(f_rmse_e)),
            "cv_rmse_std": float(np.std(f_rmse_e, ddof=1)) if len(f_rmse_e) > 1 else 0.0,
            "cv_r2_mean": float(r2_score(y_values, oof_ens)),
            "cv_spread_ratio": oof_std_e / y_train_std if y_train_std > 1e-12 else 0.0,
        }
        ens_meta = {
            "xgb_params": best_xgb[2],
            "cat_params": best_cat[2],
            "weight_xgb": w_xgb,
        }
        all_options.append((f"ensemble_xgb_cat({w_xgb:.2f}/{1.0-w_xgb:.2f})", "ens", ens_meta, oof_ens, ens_summary))

    # Pick lowest CV MAE directly (tolerance 2% for spread tiebreak when strong signal)
    best_mae = min(x[4]["cv_mae_mean"] for x in all_options)
    best_r2 = max(x[4]["cv_r2_mean"] for x in all_options)
    if best_r2 < LOW_SIGNAL_CV_R2:
        winner = min(all_options, key=lambda x: (x[4]["cv_mae_mean"], x[4]["cv_rmse_mean"]))
    else:
        shortlisted = [x for x in all_options if x[4]["cv_mae_mean"] <= best_mae * 1.02]
        winner = min(shortlisted, key=lambda x: (x[4]["cv_mae_mean"], -x[4]["cv_spread_ratio"]))

    selected_name, kind, win_params, _, cv_metrics = winner

    def _build_winner_pipeline() -> Pipeline:
        if kind == "xgb":
            return _new_pipeline(contract, win_params, use_feature_engineering=use_feature_engineering)
        if kind == "cat":
            return _new_catboost_pipeline(contract, win_params, use_feature_engineering=use_feature_engineering)
        return _new_ensemble_pipeline(
            contract,
            xgb_params=win_params["xgb_params"],
            cat_params=win_params["cat_params"],
            weight_xgb=win_params["weight_xgb"],
            use_feature_engineering=use_feature_engineering,
            early_stopping_rounds=40,
        )

    max_abs_correlation = _max_abs_feature_correlation(X_train, y_train, contract)
    signal_warning = _data_signal_warning(cv_metrics["cv_r2_mean"], max_abs_correlation)

    evaluation_model = _build_winner_pipeline()
    _fit_pipeline_with_early_stopping(evaluation_model, X_train, y_train, early_stopping_rounds=40)

    if df_test is None:
        raise ValueError("Test data is None")
    if df_test.empty:
        metrics = ModelMetrics(
            mae=float("nan"),
            rmse=float("nan"),
            r2=float("nan"),
            **cv_metrics,
            max_abs_feature_correlation=max_abs_correlation,
            data_signal_warning=signal_warning,
            selected_candidate=selected_name,
            cv_strategy=cv_strategy,
        )
        return evaluation_model, metrics, None, pd.DataFrame()

    test_data = _prepare_labeled_data(df_test, target_column, minimum_rows=1, dataset_name="Test")
    metrics, eval_result, holdout_df = _evaluate_holdout_bundle(
        evaluation_model=evaluation_model,
        train_data=train_data,
        test_data=test_data,
        contract=contract,
        cv_metrics=cv_metrics,
        cv_strategy=cv_strategy,
        selected_name=selected_name,
        max_abs_correlation=max_abs_correlation,
        signal_warning=signal_warning,
    )

    full_data = pd.concat([train_data, test_data], axis=0)
    final_model = _build_winner_pipeline()
    _fit_pipeline_with_early_stopping(
        final_model,
        builder.extract_features(full_data, is_training=True),
        full_data[target_column],
        early_stopping_rounds=40,
    )
    return final_model, metrics, eval_result, holdout_df
