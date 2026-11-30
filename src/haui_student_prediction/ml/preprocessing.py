from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ENGINEERED_FEATURE_SOURCES: dict[str, tuple[str, ...]] = {
    "eng_process_mean": ("tx1_score", "tx2_score", "midterm_score"),
    "eng_score_trend": ("midterm_score", "tx1_score"),
    "eng_process_std": ("tx1_score", "tx2_score", "midterm_score"),
    "eng_engagement_index": ("lms_learning_percentage", "absence_percentage"),
    "eng_absence_effective": ("absence_percentage",),
    "eng_psych_balance": ("motivation_score", "interaction_score", "stress_score"),
}


def available_engineered_features(num_cols: List[str]) -> list[str]:
    """Return engineered feature names applicable given the input numeric columns."""
    col_set = set(num_cols)
    result: list[str] = []
    if {"tx1_score", "midterm_score"}.issubset(col_set):
        result.append("eng_process_mean")
        result.append("eng_score_trend")
        result.append("eng_process_std")
    if {"lms_learning_percentage", "absence_percentage"}.issubset(col_set):
        result.append("eng_engagement_index")
    if "absence_percentage" in col_set:
        result.append("eng_absence_effective")
    if {"motivation_score", "interaction_score", "stress_score"}.issubset(col_set):
        result.append("eng_psych_balance")
    return result


class EducationalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leakage-free pedagogical interaction features inside an sklearn Pipeline."""

    def __init__(self, num_cols: List[str]):
        self.num_cols = list(num_cols)

    def fit(self, X: pd.DataFrame, y=None):
        self.engineered_cols_ = available_engineered_features(self.num_cols)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        eng_cols = getattr(self, "engineered_cols_", available_engineered_features(self.num_cols))
        if not eng_cols:
            return df

        if "eng_process_mean" in eng_cols:
            score_cols = [c for c in ("tx1_score", "tx2_score", "midterm_score") if c in df.columns]
            scores_num = df[score_cols].apply(pd.to_numeric, errors="coerce")
            df["eng_process_mean"] = scores_num.mean(axis=1)
            df["eng_process_std"] = scores_num.std(axis=1, ddof=0).fillna(0.0)
            tx1 = pd.to_numeric(df["tx1_score"], errors="coerce")
            mid = pd.to_numeric(df["midterm_score"], errors="coerce")
            df["eng_score_trend"] = mid - tx1

        if "eng_engagement_index" in eng_cols:
            lms = pd.to_numeric(df["lms_learning_percentage"], errors="coerce")
            absence = pd.to_numeric(df["absence_percentage"], errors="coerce")
            df["eng_engagement_index"] = (lms / 100.0) * (1.0 - np.clip(absence, 0.0, 100.0) / 100.0) * 10.0

        if "eng_absence_effective" in eng_cols:
            absence = pd.to_numeric(df["absence_percentage"], errors="coerce")
            df["eng_absence_effective"] = np.clip(10.0 - 0.5 * absence, 0.0, 10.0)

        if "eng_psych_balance" in eng_cols:
            mot = pd.to_numeric(df["motivation_score"], errors="coerce")
            inter = pd.to_numeric(df["interaction_score"], errors="coerce")
            stress = pd.to_numeric(df["stress_score"], errors="coerce")
            df["eng_psych_balance"] = 0.45 * mot + 0.30 * inter + 0.25 * (6.0 - stress)

        return df


def build_preprocessing_pipeline(
    num_cols: List[str],
    cat_cols: List[str],
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build a leakage-safe preprocessing ColumnTransformer.

    Handles:
      * numeric columns: median imputation (plus optional StandardScaler for linear models).
      * categorical columns: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    transformers = []

    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        num_transformer = Pipeline(steps=steps)
        transformers.append(("num", num_transformer, num_cols))

    if cat_cols:
        cat_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", cat_transformer, cat_cols))

    if not transformers:
        raise ValueError(
            "Cannot build preprocessing pipeline: no numeric or categorical columns provided"
        )

    return ColumnTransformer(transformers=transformers)


def build_enhanced_preprocessing_pipeline(
    num_cols: List[str],
    cat_cols: List[str],
    *,
    scale_numeric: bool = False,
    use_feature_engineering: bool = True,
) -> Pipeline | ColumnTransformer:
    """Build preprocessing pipeline optionally preceded by EducationalFeatureEngineer."""
    if not use_feature_engineering:
        ct = build_preprocessing_pipeline(num_cols, cat_cols, scale_numeric=scale_numeric)
        ct.sparse_threshold = 0.0
        return ct

    eng_cols = available_engineered_features(num_cols)
    if not eng_cols:
        ct = build_preprocessing_pipeline(num_cols, cat_cols, scale_numeric=scale_numeric)
        ct.sparse_threshold = 0.0
        return ct

    ct = build_preprocessing_pipeline(
        list(num_cols) + eng_cols,
        cat_cols,
        scale_numeric=scale_numeric,
    )
    ct.sparse_threshold = 0.0
    return Pipeline(
        steps=[
            ("engineer", EducationalFeatureEngineer(num_cols)),
            ("columns", ct),
        ]
    )
