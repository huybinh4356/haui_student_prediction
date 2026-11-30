"""Benchmark all 7 candidate machine learning algorithms on HaUI historical student dataset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from haui_student_prediction.data.training_dataset import (
    TARGET_COLUMN,
    load_historical_training_dataset,
)
from haui_student_prediction.eda.evaluation_charts import (
    plot_ablation_mae,
    plot_lasso_sensitivity,
    plot_model_comparison_bars,
    plot_multi_model_residuals,
)
from haui_student_prediction.features.feature_contract import FeatureContract
from haui_student_prediction.ml.model_comparison import (
    run_ablation_study,
    run_lasso_sensitivity_analysis,
    run_model_benchmark,
)


def main() -> None:
    out_dir = Path("outputs/model_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path("data/du_lieu_lich_su_huan_luyen_chuan_hoa.csv")
    print(f"Đang nạp dữ liệu từ: {data_path}")
    df = load_historical_training_dataset(str(data_path))

    num_candidates = [
        "tx1_score",
        "tx2_score",
        "midterm_score",
        "absence_percentage",
        "lms_learning_percentage",
        "interaction_score",
        "stress_score",
        "motivation_score",
    ]
    cat_candidates = ["works_part_time", "major", "course_id"]
    num_cols = [c for c in num_candidates if c in df.columns and df[c].nunique(dropna=True) > 1]
    cat_cols = [c for c in cat_candidates if c in df.columns and df[c].nunique(dropna=True) > 1]

    contract = FeatureContract(
        numerical_features=num_cols,
        categorical_features=cat_cols,
        target_column=TARGET_COLUMN,
    )

    print(f"Đặc trưng sử dụng ({len(contract.get_all_features())}): {contract.get_all_features()}")
    print("Đang chạy so sánh 7 mô hình (Baseline, Ridge, Lasso, Random Forest, XGBoost, CatBoost, Ensemble)...")
    res = run_model_benchmark(
        df,
        contract,
        test_size=0.2,
        random_state=42,
        cv_folds=5,
        use_feature_engineering=True,
        include_ensemble=True,
    )
    ablation_df = run_ablation_study(df, contract, test_size=0.2, random_state=42)
    lasso_sens_df, lasso_paths = run_lasso_sensitivity_analysis(df, contract, test_size=0.2, random_state=42)

    res.model_metrics.to_csv(out_dir / "model_metrics.csv", index=False, encoding="utf-8-sig")
    res.cross_validation_results.to_csv(out_dir / "cross_validation_results.csv", index=False, encoding="utf-8-sig")
    res.test_predictions.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    res.residual_analysis.to_csv(out_dir / "residual_analysis.csv", index=False, encoding="utf-8-sig")
    res.feature_importance.to_csv(out_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    ablation_df.to_csv(out_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")
    lasso_sens_df.to_csv(out_dir / "lasso_sensitivity.csv", index=False, encoding="utf-8-sig")
    (out_dir / "lasso_coef_paths.json").write_text(
        json.dumps(lasso_paths, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== BẢNG TỔNG HỢP SO SÁNH 7 THUẬT TOÁN ===")
    print(
        res.model_metrics[
            ["model_name", "cv_mae_mean", "cv_mae_std", "test_mae", "test_rmse", "test_r2", "spread_ratio", "fit_seconds"]
        ].to_string(index=False)
    )
    print(f"\nTrạng thái nghiệm thu: {res.acceptance_status}")

    for fig, fname in [
        (plot_model_comparison_bars(res.model_metrics), "model_comparison_bars.png"),
        (plot_multi_model_residuals(res.test_predictions), "actual_vs_predicted_benchmark.png"),
        (plot_ablation_mae(ablation_df), "ablation_mae.png"),
        (plot_lasso_sensitivity(lasso_sens_df, lasso_paths), "lasso_sensitivity.png"),
    ]:
        fig.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"Đã lưu đầy đủ bảng số liệu và 4 biểu đồ so sánh vào: {out_dir}")


if __name__ == "__main__":
    main()
