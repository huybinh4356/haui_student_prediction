import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from haui_student_prediction.features.feature_contract import FeatureContract
from haui_student_prediction.ml.data_splitting import split_train_test
from haui_student_prediction.ml.ensemble_regressor import (
    WeightedEnsembleRegressor,
    find_optimal_blend_weight,
)
from haui_student_prediction.ml.model_comparison import (
    run_ablation_study,
    run_lasso_sensitivity_analysis,
    run_model_benchmark,
)
from haui_student_prediction.ml.model_explainability import tree_feature_contributions
from haui_student_prediction.ml.preprocessing import (
    EducationalFeatureEngineer,
    build_enhanced_preprocessing_pipeline,
)
from haui_student_prediction.ml.xgboost_regressor import train_enhanced_and_evaluate


def _make_synthetic_haui_df(n: int = 160, repeat_students: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    tx1 = np.clip(rng.normal(6.5, 1.5, n), 1.0, 10.0)
    tx2 = np.clip(tx1 + rng.normal(0.0, 0.7, n), 1.0, 10.0)
    mid = np.clip(0.5 * tx1 + 0.5 * tx2 + rng.normal(0.0, 0.6, n), 1.0, 10.0)
    absence = np.clip(rng.normal(10.0, 7.0, n), 0.0, 45.0)
    lms = np.clip(rng.normal(75.0, 15.0, n), 15.0, 100.0)
    interaction = np.clip(rng.normal(3.5, 0.8, n), 1.0, 5.0)
    stress = np.clip(rng.normal(2.8, 0.8, n), 1.0, 5.0)
    motivation = np.clip(rng.normal(3.6, 0.8, n), 1.0, 5.0)
    target = np.clip(
        0.25 * tx1 + 0.25 * tx2 + 0.45 * mid - 0.03 * absence + 0.01 * lms
        + 0.15 * motivation - 0.10 * stress + rng.normal(0.0, 0.15, n),
        0.0,
        10.0,
    )
    ids = [f"SV_{i % (n // 2):03d}" for i in range(n)] if repeat_students else [f"SV_{i:04d}" for i in range(n)]
    return pd.DataFrame({
        "student_id": ids,
        "tx1_score": np.round(tx1, 2),
        "tx2_score": np.round(tx2, 2),
        "midterm_score": np.round(mid, 2),
        "absence_percentage": np.round(absence, 1),
        "lms_learning_percentage": np.round(lms, 1),
        "interaction_score": np.round(interaction, 2),
        "stress_score": np.round(stress, 2),
        "motivation_score": np.round(motivation, 2),
        "works_part_time": rng.choice([True, False], n),
        "major": rng.choice(["Công nghệ thông tin", "Khoa học máy tính"], n),
        "course_id": rng.choice(["IT601", "IT602"], n),
        "target_final_exam_score": np.round(target, 2),
    })


def _contract() -> FeatureContract:
    return FeatureContract(
        numerical_features=[
            "tx1_score", "tx2_score", "midterm_score", "absence_percentage",
            "lms_learning_percentage", "interaction_score", "stress_score", "motivation_score",
        ],
        categorical_features=["works_part_time", "major", "course_id"],
        target_column="target_final_exam_score",
    )


def test_stratified_split_preserves_distribution_and_group_split_takes_priority():
    df = _make_synthetic_haui_df(200, repeat_students=False)
    tr, te = split_train_test(
        df, test_size=0.2, random_state=42, target_column="target_final_exam_score", stratify_bins=5
    )
    assert len(tr) == 160 and len(te) == 40
    assert abs(tr["target_final_exam_score"].mean() - te["target_final_exam_score"].mean()) < 0.35

    df_grp = _make_synthetic_haui_df(160, repeat_students=True)
    tr_g, te_g = split_train_test(
        df_grp, test_size=0.2, random_state=42, target_column="target_final_exam_score", stratify_bins=5
    )
    assert set(tr_g["student_id"]).isdisjoint(set(te_g["student_id"]))


def test_educational_feature_engineer_creates_pedagogical_features_without_leakage():
    df = _make_synthetic_haui_df(40)
    contract = _contract()
    eng = EducationalFeatureEngineer(contract.numerical_features)
    X_in = df[contract.get_all_features()]
    X_out = eng.fit_transform(X_in)
    for col in (
        "eng_process_mean",
        "eng_score_trend",
        "eng_process_std",
        "eng_engagement_index",
        "eng_absence_effective",
        "eng_psych_balance",
    ):
        assert col in X_out.columns
        assert np.isfinite(X_out[col].to_numpy(dtype=float)).all()
    assert "target_final_exam_score" not in X_out.columns


def test_weighted_ensemble_pickling_and_exact_treeshap_additivity(tmp_path):
    df = _make_synthetic_haui_df(120)
    contract = _contract()
    X = df[contract.get_all_features()]
    y = df[contract.target_column].to_numpy(dtype=float)

    prep = build_enhanced_preprocessing_pipeline(
        contract.numerical_features, contract.categorical_features, scale_numeric=False, use_feature_engineering=True
    )
    pipe = Pipeline([
        ("preprocessor", prep),
        ("regressor", WeightedEnsembleRegressor(
            xgb_params={"n_estimators": 80, "max_depth": 3, "learning_rate": 0.08},
            cat_params={"iterations": 80, "depth": 4, "learning_rate": 0.08},
            weight_xgb=0.6,
            early_stopping_rounds=10,
            random_state=42,
        )),
    ])
    pipe.fit(X, y)

    artifact = tmp_path / "ensemble.joblib"
    joblib.dump(pipe, artifact)
    reloaded = joblib.load(artifact)

    preds = reloaded.predict(X.iloc[:20])
    contribs = tree_feature_contributions(reloaded, X.iloc[:20], contract.get_all_features())
    reconstructed = contribs[contract.get_all_features()].sum(axis=1).to_numpy() + contribs["__baseline__"].to_numpy()
    assert np.allclose(reconstructed, preds, atol=1e-3)

    w = find_optimal_blend_weight(y, y + 0.1, y + 0.5)
    assert 0.0 <= w <= 1.0 and w > 0.7


def test_train_enhanced_and_evaluate_reports_honest_pre_refit_holdout():
    df = _make_synthetic_haui_df(160)
    contract = _contract()
    tr, te = split_train_test(
        df, test_size=0.2, random_state=42, target_column=contract.target_column, stratify_bins=5
    )
    model, metrics, eval_result, holdout_df = train_enhanced_and_evaluate(
        tr, te, contract, n_splits=5, use_feature_engineering=True, include_ensemble=True
    )
    assert model is not None
    assert eval_result is not None
    assert eval_result.mae == pytest.approx(metrics.mae, abs=1e-6)
    assert len(holdout_df) == len(te)
    assert "absolute_error" in holdout_df.columns
    assert metrics.r2 > 0.85
    assert "StratifiedKFold" in metrics.cv_strategy


def test_benchmark_ablation_and_lasso_sensitivity_pipeline():
    df = _make_synthetic_haui_df(140)
    contract = _contract()
    bench = run_model_benchmark(
        df, contract, test_size=0.2, random_state=42, cv_folds=3, use_feature_engineering=True, include_ensemble=True
    )
    assert len(bench.model_metrics) == 7
    assert "Ensemble (XGB+CatBoost)" in set(bench.model_metrics["model_name"])
    assert "Chọn theo CV MAE" in bench.acceptance_status

    abl = run_ablation_study(df, contract, test_size=0.2, random_state=42)
    assert len(abl) >= 5
    assert "Kịch bản đặc trưng" in abl.columns

    sens_df, coef_paths = run_lasso_sensitivity_analysis(df, contract, test_size=0.2, random_state=42)
    assert len(sens_df) == 5
    assert len(coef_paths) >= 2
