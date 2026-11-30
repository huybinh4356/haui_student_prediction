"""Shared Vietnamese model-evaluation chart builders used by both PyQt6 UI and reports."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from haui_student_prediction.data.column_mapping import get_column_vietnamese_label

SHORT_VN_LABELS = {
    "tx1_score": "Điểm TX1",
    "tx2_score": "Điểm TX2",
    "midterm_score": "Điểm giữa kỳ",
    "absence_percentage": "Tỷ lệ nghỉ học (%)",
    "lms_learning_percentage": "Tỷ lệ học LMS (%)",
    "interaction_score": "Mức độ tương tác",
    "stress_score": "Mức độ stress",
    "motivation_score": "Động lực học tập",
    "works_part_time": "Đi làm thêm",
    "major": "Ngành học",
    "course_id": "Mã học phần",
    "target_final_exam_score": "Điểm cuối kỳ",
}

NAVY = "#1B365D"
BLUE = "#335C81"
GREEN = "#2E6B3E"
SAGE = "#5B7B65"
RED = "#B85D4F"
ORANGE = "#D97706"


def _vn_short(col: str) -> str:
    clean = col.split("__", 1)[-1]
    if clean in SHORT_VN_LABELS:
        return SHORT_VN_LABELS[clean]
    return get_column_vietnamese_label(clean)


def _setup_axes_style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.5)


def plot_actual_vs_predicted_and_residuals(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    mae: float,
    r2: float,
    title_suffix: str = "",
) -> plt.Figure:
    """Biểu đồ song song: Thực tế vs Dự đoán và Phân phối sai số phần dư (100% tiếng Việt)."""
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    residuals = yt - yp

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax1.scatter(yt, yp, alpha=0.35, s=22, color=BLUE, edgecolors="none", label="Bản ghi kiểm thử")
    lo = max(0.0, float(min(np.min(yt), np.min(yp))) - 0.5)
    hi = min(10.2, float(max(np.max(yt), np.max(yp))) + 0.5)
    ax1.plot([lo, hi], [lo, hi], color="#C0392B", linestyle="--", lw=1.6, label="Đường lý tưởng (y = x)")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Điểm thực tế (thang 0–10)", fontsize=9.5)
    ax1.set_ylabel("Điểm dự đoán (thang 0–10)", fontsize=9.5)
    suffix = f" ({title_suffix})" if title_suffix else ""
    ax1.set_title(f"Thực tế và Dự đoán{suffix}\nMAE = {mae:.4f} | R² = {r2:.4f}", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)
    _setup_axes_style(ax1)

    ax2.hist(residuals, bins=28, color=SAGE, alpha=0.85, edgecolor="white")
    ax2.axvline(0.0, color="#C0392B", linestyle="--", lw=1.6, label="Sai số = 0")
    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))
    ax2.axvline(mean_res, color=NAVY, linestyle=":", lw=1.6, label=f"Trung bình: {mean_res:+.4f}")
    ax2.set_xlabel("Phần dư (Thực tế − Dự đoán, điểm)", fontsize=9.5)
    ax2.set_ylabel("Số bản ghi", fontsize=9.5)
    ax2.set_title(f"Phân phối phần dư\nĐộ lệch chuẩn = {std_res:.4f} điểm", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    _setup_axes_style(ax2)

    fig.tight_layout()
    return fig


def plot_grade_band_mae(grade_band_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ cột sai số MAE theo 4 khoảng điểm học lực."""
    fig, ax = plt.subplots(figsize=(10.2, 4.2))
    labels = []
    maes = []
    for _, row in grade_band_df.iterrows():
        raw_mae = str(row.get("MAE (Sai số TB)", "—")).replace(",", ".")
        try:
            val = float(raw_mae)
        except ValueError:
            val = 0.0
        cnt = int(row.get("Số lượng SV", 0))
        name = str(row.get("Khoảng điểm học lực", ""))
        labels.append(f"{name}\n(n = {cnt})")
        maes.append(val)

    x = np.arange(len(labels))
    colors = [GREEN, BLUE, ORANGE, RED][: len(labels)]
    bars = ax.bar(x, maes, color=colors, width=0.52, edgecolor="white")
    for b, v in zip(bars, maes):
        ax.text(b.get_x() + b.get_width() / 2, v + max(maes, default=0.05) * 0.025,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Sai số tuyệt đối trung bình MAE (điểm)", fontsize=9.5)
    ax.set_title("Sai số dự đoán MAE theo từng khoảng điểm học lực", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(maes, default=0.1) * 1.2 + 0.005)
    _setup_axes_style(ax)
    fig.tight_layout()
    return fig


def plot_treeshap_importance(feature_effects: dict[str, dict[str, float]] | pd.Series) -> plt.Figure:
    """Biểu đồ thanh ngang mức độ đóng góp đặc trưng TreeSHAP (nhãn tiếng Việt)."""
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    if isinstance(feature_effects, pd.Series):
        items = [(str(k), float(v)) for k, v in feature_effects.items()]
    else:
        items = [
            (str(k), float(v.get("mean_absolute_points", 0.0)))
            for k, v in feature_effects.items()
        ]
    items.sort(key=lambda pair: pair[1])
    if not items:
        ax.text(0.5, 0.5, "Chưa có dữ liệu đóng góp TreeSHAP.", ha="center", va="center")
        ax.axis("off")
        return fig

    names = [_vn_short(k) for k, _ in items]
    vals = [v for _, v in items]
    bars = ax.barh(names, vals, color=BLUE, height=0.62, edgecolor="white")
    max_v = max(vals) if vals else 0.1
    for b, v in zip(bars, vals):
        ax.text(v + max_v * 0.015, b.get_y() + b.get_height() / 2,
                f"{v:.4f}", va="center", ha="left", fontsize=8.8)
    ax.set_xlim(0, max_v * 1.18 + 0.005)
    ax.set_xlabel("Trung bình trị tuyệt đối đóng góp TreeSHAP (điểm)", fontsize=9.5)
    ax.set_title("Mức độ đóng góp của các đặc trưng (TreeSHAP)", fontsize=11, fontweight="bold")
    _setup_axes_style(ax)
    fig.tight_layout()
    return fig


def plot_subgroup_mae(holdout_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ sai số MAE theo các lát cắt nhóm dữ liệu (Ngành học, Mã học phần, Đi làm thêm)."""
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    if holdout_df is None or holdout_df.empty or "absolute_error" not in holdout_df.columns:
        ax.text(0.5, 0.5, "Chưa có dữ liệu phân nhóm kiểm thử.", ha="center", va="center")
        ax.axis("off")
        return fig

    rows = []
    for col, prefix in [("major", "Ngành"), ("course_id", "HP"), ("works_part_time", "Làm thêm")]:
        if col not in holdout_df.columns:
            continue
        for val, grp in holdout_df.groupby(col, dropna=True):
            if len(grp) < 2:
                continue
            label_val = ("Có" if str(val).lower() in ("true", "1", "có") else "Không") if col == "works_part_time" else str(val)
            short_val = (
                label_val.replace("Công nghệ thông tin", "CNTT")
                .replace("Hệ thống thông tin", "HTTT")
                .replace("Khoa học máy tính", "KHMT")
                .replace("Kỹ thuật phần mềm", "KTPM")
            )
            rows.append((f"{prefix}: {short_val}\n(n={len(grp)})", float(grp["absolute_error"].mean())))

    if not rows:
        ax.text(0.5, 0.5, "Dữ liệu kiểm thử chưa có cột phân nhóm (Ngành học, Mã học phần, Làm thêm).", ha="center", va="center")
        ax.axis("off")
        return fig

    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    xs = np.arange(len(labels))
    bars = ax.bar(xs, vals, color=BLUE, width=0.58, edgecolor="white")
    max_v = max(vals) if vals else 0.1
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max_v * 0.025, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8.3)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.3, rotation=18, ha="right")
    ax.set_ylabel("MAE kiểm thử (điểm)", fontsize=9.5)
    ax.set_title("Sai số MAE của mô hình theo từng nhóm sinh viên (Ngành, Học phần, Làm thêm)", fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, max_v * 1.22 + 0.005)
    _setup_axes_style(ax)
    fig.tight_layout()
    return fig


def plot_model_comparison_bars(model_metrics_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ song song so sánh MAE và R² trên tập Test giữa các thuật toán."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    df = model_metrics_df.copy()
    short_names = [
        str(m).replace("Baseline (Mean)", "Baseline")
        .replace("Random Forest", "Random\nForest")
        .replace("Ensemble (XGB+CatBoost)", "Ensemble\n(XGB+CB)")
        for m in df["model_name"]
    ]
    xs = np.arange(len(short_names))

    colors_mae = [GREEN if "Ensemble" in str(m) else BLUE for m in df["model_name"]]
    b1 = ax1.bar(xs, df["test_mae"], color=colors_mae, width=0.56, edgecolor="white")
    max_mae = float(df["test_mae"].max()) if len(df) else 1.0
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + max_mae * 0.02, f"{h:.4f}",
                 ha="center", va="bottom", fontsize=8.2)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylabel("MAE trên tập Test (điểm)", fontsize=9.5)
    ax1.set_title("Sai số tuyệt đối trung bình (MAE) trên tập Test", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max_mae * 1.18 + 0.01)
    _setup_axes_style(ax1)

    b2 = ax2.bar(xs, df["test_r2"], color=SAGE, width=0.56, edgecolor="white")
    for b in b2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, max(h, 0.0) + 0.02, f"{h:.4f}",
                 ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylabel("Hệ số xác định (R²)", fontsize=9.5)
    ax2.set_title("Mức độ phù hợp (R²) trên tập Test", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(min(-0.05, float(df["test_r2"].min()) - 0.05), 1.13)
    _setup_axes_style(ax2)

    fig.tight_layout()
    return fig


def plot_multi_model_residuals(
    test_predictions_df: pd.DataFrame,
    models: list[str] | None = None,
) -> plt.Figure:
    """Biểu đồ Thực tế vs Dự đoán và phân phối phần dư chồng lớp của các mô hình hàng đầu."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    y_true = test_predictions_df["actual_final_exam_score"].to_numpy(dtype=float)
    candidates = models or ["Lasso", "XGBoost", "CatBoost", "Ensemble (XGB+CatBoost)"]
    palette = ["#2CA02C", "#1F77B4", "#FF7F0E", "#7C3AED"]
    drawn = 0
    for idx, m_name in enumerate(candidates):
        col = f"pred__{m_name}"
        if col not in test_predictions_df.columns:
            continue
        yp = test_predictions_df[col].to_numpy(dtype=float)
        color = palette[idx % len(palette)]
        ax1.scatter(y_true, yp, alpha=0.25, s=14, color=color, edgecolors="none", label=m_name)
        ax2.hist(y_true - yp, bins=30, histtype="step", lw=1.7, color=color, label=m_name)
        drawn += 1

    if drawn == 0:
        ax1.text(0.5, 0.5, "Chưa có dữ liệu dự đoán.", ha="center", va="center")
        ax1.axis("off")
        ax2.axis("off")
        return fig

    lo = max(0.0, float(np.min(y_true)) - 0.5)
    hi = min(10.2, float(np.max(y_true)) + 0.5)
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Đường lý tưởng (y = x)")
    ax1.set_xlabel("Điểm cuối kỳ trong tập Test", fontsize=9.5)
    ax1.set_ylabel("Điểm dự đoán", fontsize=9.5)
    ax1.set_title("So sánh điểm thực tế và điểm dự đoán", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2)
    _setup_axes_style(ax1)

    ax2.axvline(0.0, color="#444444", linestyle="--", lw=1.0)
    ax2.set_xlabel("Phần dư (Thực tế − Dự đoán, điểm)", fontsize=9.5)
    ax2.set_ylabel("Số bản ghi", fontsize=9.5)
    ax2.set_title("Phân phối phần dư các mô hình", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.2)
    _setup_axes_style(ax2)

    fig.tight_layout()
    return fig


def plot_ablation_mae(ablation_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ thanh ngang thay đổi MAE khi loại bỏ từng nhóm đặc trưng."""
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    labels = ablation_df["Kịch bản đặc trưng"].tolist()
    vals = ablation_df["test_mae"].to_numpy(dtype=float)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=BLUE, height=0.58, edgecolor="white")
    max_v = float(np.max(vals)) if len(vals) else 0.1
    for b, v in zip(bars, vals):
        ax.text(v + max_v * 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}",
                va="center", ha="left", fontsize=8.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, max_v * 1.18 + 0.01)
    ax.set_xlabel("MAE trên tập Test (điểm)", fontsize=9.5)
    ax.set_title("Thay đổi sai số MAE khi loại bỏ từng nhóm đặc trưng", fontsize=10.8, fontweight="bold")
    _setup_axes_style(ax)
    fig.tight_layout()
    return fig


def plot_lasso_sensitivity(
    sens_df: pd.DataFrame,
    coef_paths: dict[str, list[float]],
) -> plt.Figure:
    """Biểu đồ đường biến thiên hệ số và số đặc trưng khác 0 của Lasso theo alpha."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))
    alphas = sens_df["alpha"].to_numpy(dtype=float)
    for feat_key, values in coef_paths.items():
        ax1.plot(alphas, values, marker="o", lw=1.8, label=_vn_short(feat_key))
    ax1.set_xscale("log")
    ax1.axhline(0.0, color="#666666", lw=0.8, linestyle="--")
    ax1.set_xlabel("Tham số điều chuẩn α (thang log)", fontsize=9.5)
    ax1.set_ylabel("Giá trị hệ số", fontsize=9.5)
    ax1.set_title("Đường biến thiên hệ số Lasso theo α", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2)
    _setup_axes_style(ax1)

    nonzeros = sens_df["nonzero_count"].to_numpy(dtype=int)
    ax2.plot(alphas, nonzeros, marker="s", lw=2.0, color=NAVY)
    for a, nz in zip(alphas, nonzeros):
        ax2.text(a, nz + 0.45, str(nz), ha="center", fontsize=8.8)
    ax2.set_xscale("log")
    ax2.set_ylim(-0.5, max(nonzeros, default=10) + 2.5)
    ax2.set_xlabel("Tham số điều chuẩn α (thang log)", fontsize=9.5)
    ax2.set_ylabel("Số hệ số khác 0", fontsize=9.5)
    ax2.set_title("Mức độ co đặc trưng về 0 của Lasso", fontsize=10.5, fontweight="bold")
    _setup_axes_style(ax2)

    fig.tight_layout()
    return fig


def plot_uci_cv_comparison(uci_metrics_df: pd.DataFrame, subject_label: str) -> plt.Figure:
    """Biểu đồ cột MAE kiểm định chéo ± ĐLC kèm MAE kiểm thử cho bộ dữ liệu UCI."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))
    models = uci_metrics_df["model"].tolist()
    xs = np.arange(len(models))
    cv_means = uci_metrics_df["cv_mae_mean"].to_numpy(dtype=float)
    cv_stds = uci_metrics_df["cv_mae_std"].to_numpy(dtype=float)

    ax1.bar(xs, cv_means, yerr=cv_stds, capsize=5, color=BLUE, width=0.5, edgecolor="white")
    top_y = float(np.max(cv_means + cv_stds)) if len(cv_means) else 1.0
    for i, (m, s) in enumerate(zip(cv_means, cv_stds)):
        ax1.text(i, m + s + top_y * 0.03, f"{m:.4f}", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(models, fontsize=9.2)
    ax1.set_ylabel("MAE kiểm định chéo ± ĐLC (điểm)", fontsize=9.2)
    ax1.set_title(f"UCI {subject_label} — MAE kiểm định chéo", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, top_y * 1.22 + 0.02)
    _setup_axes_style(ax1)

    test_maes = uci_metrics_df["mae"].to_numpy(dtype=float)
    r2s = uci_metrics_df["r2"].to_numpy(dtype=float)
    b2 = ax2.bar(xs, test_maes, color=SAGE, width=0.5, edgecolor="white")
    top_t = float(np.max(test_maes)) if len(test_maes) else 1.0
    for i, (b, v, r2v) in enumerate(zip(b2, test_maes, r2s)):
        ax2.text(b.get_x() + b.get_width() / 2, v + top_t * 0.025,
                 f"{v:.4f}\n(R²={r2v:.3f})", ha="center", va="bottom", fontsize=8.3)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(models, fontsize=9.2)
    ax2.set_ylabel("MAE kiểm thử độc lập (điểm)", fontsize=9.2)
    ax2.set_title(f"UCI {subject_label} — MAE & R² kiểm thử", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, top_t * 1.28 + 0.02)
    _setup_axes_style(ax2)

    fig.tight_layout()
    return fig
