import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from haui_student_prediction.eda.evaluation_charts import (
    plot_ablation_mae,
    plot_actual_vs_predicted_and_residuals,
    plot_grade_band_mae,
    plot_lasso_sensitivity,
    plot_model_comparison_bars,
    plot_multi_model_residuals,
    plot_subgroup_mae,
    plot_treeshap_importance,
    plot_uci_cv_comparison,
)
from haui_student_prediction.ml.accuracy_evaluator import compute_all_accuracy_metrics


def test_all_nine_shared_vietnamese_evaluation_charts_render_cleanly():
    rng = np.random.default_rng(42)
    y_true = np.clip(rng.normal(6.5, 1.8, size=120), 0.5, 10.0)
    y_pred = np.clip(y_true + rng.normal(0.0, 0.25, size=120), 0.0, 10.0)
    eval_res = compute_all_accuracy_metrics(y_true, y_pred)

    f1 = plot_actual_vs_predicted_and_residuals(y_true, y_pred, eval_res.mae, eval_res.r2)
    assert len(f1.axes) == 2
    assert "Thực tế và Dự đoán" in f1.axes[0].get_title()
    plt.close(f1)

    f2 = plot_grade_band_mae(eval_res.grade_band_metrics)
    assert len(f2.axes) == 1
    assert "khoảng điểm" in f2.axes[0].get_title()
    plt.close(f2)

    effects = {
        "midterm_score": {"mean_absolute_points": 0.48, "mean_signed_points": 0.01},
        "tx1_score": {"mean_absolute_points": 0.32, "mean_signed_points": -0.01},
        "absence_percentage": {"mean_absolute_points": 0.14, "mean_signed_points": -0.02},
    }
    f3 = plot_treeshap_importance(effects)
    assert len(f3.axes) == 1
    assert "TreeSHAP" in f3.axes[0].get_title()
    plt.close(f3)

    holdout_df = pd.DataFrame({
        "major": rng.choice(["Công nghệ thông tin", "Khoa học máy tính"], size=120),
        "course_id": rng.choice(["IT601", "IT602"], size=120),
        "works_part_time": rng.choice([True, False], size=120),
        "absolute_error": np.abs(y_true - y_pred),
    })
    f4 = plot_subgroup_mae(holdout_df)
    assert len(f4.axes) == 1
    assert "nhóm sinh viên" in f4.axes[0].get_title()
    plt.close(f4)

    bench_df = pd.DataFrame({
        "model_name": ["Baseline (Mean)", "Ridge", "Lasso", "Random Forest", "XGBoost", "CatBoost", "Ensemble (XGB+CatBoost)"],
        "test_mae": [0.80, 0.14, 0.14, 0.11, 0.05, 0.04, 0.038],
        "test_r2": [0.00, 0.97, 0.97, 0.98, 0.996, 0.997, 0.998],
    })
    f5 = plot_model_comparison_bars(bench_df)
    assert len(f5.axes) == 2
    plt.close(f5)

    preds_df = pd.DataFrame({
        "actual_final_exam_score": y_true,
        "pred__Lasso": y_pred + 0.1,
        "pred__XGBoost": y_pred,
        "pred__CatBoost": y_pred - 0.05,
        "pred__Ensemble (XGB+CatBoost)": y_pred - 0.02,
    })
    f6 = plot_multi_model_residuals(preds_df)
    assert len(f6.axes) == 2
    plt.close(f6)

    abl_df = pd.DataFrame({
        "Kịch bản đặc trưng": ["Đầy đủ đặc trưng", "Bỏ nhóm khảo sát", "Bỏ điểm quá trình"],
        "test_mae": [0.04, 0.19, 0.58],
    })
    f7 = plot_ablation_mae(abl_df)
    assert len(f7.axes) == 1
    plt.close(f7)

    sens_df = pd.DataFrame({
        "alpha": [0.001, 0.01, 0.1, 1.0],
        "nonzero_count": [11, 9, 5, 1],
    })
    coef_paths = {
        "midterm_score": [0.42, 0.40, 0.35, 0.10],
        "tx1_score": [0.28, 0.26, 0.20, 0.0],
    }
    f8 = plot_lasso_sensitivity(sens_df, coef_paths)
    assert len(f8.axes) == 2
    plt.close(f8)

    uci_df = pd.DataFrame({
        "model": ["XGBoost", "CatBoost", "Random Forest"],
        "cv_mae_mean": [0.40, 0.41, 0.43],
        "cv_mae_std": [0.07, 0.08, 0.07],
        "mae": [0.36, 0.37, 0.37],
        "r2": [0.84, 0.84, 0.85],
    })
    f9 = plot_uci_cv_comparison(uci_df, "Tiếng Bồ Đào Nha (POR)")
    assert len(f9.axes) == 2
    plt.close(f9)
