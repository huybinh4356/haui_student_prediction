from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from xgboost import DMatrix

from haui_student_prediction.ml.preprocessing import ENGINEERED_FEATURE_SOURCES


def _get_transformed_feature_names(preprocessor) -> list[str]:
    if hasattr(preprocessor, "get_feature_names_out"):
        try:
            return list(preprocessor.get_feature_names_out())
        except Exception:
            pass
    if hasattr(preprocessor, "named_steps") and "columns" in preprocessor.named_steps:
        return list(preprocessor.named_steps["columns"].get_feature_names_out())
    raise RuntimeError("Cannot determine transformed feature names from preprocessor.")


def _extract_raw_tree_contribs(regressor, transformed: np.ndarray) -> np.ndarray:
    arr = np.asarray(transformed, dtype=float)
    if hasattr(regressor, "predict_shap_contribs"):
        return np.asarray(regressor.predict_shap_contribs(arr), dtype=float)
    if isinstance(regressor, CatBoostRegressor):
        return np.asarray(
            regressor.get_feature_importance(Pool(arr), type="ShapValues"),
            dtype=float,
        )
    if hasattr(regressor, "get_booster"):
        booster = regressor.get_booster()
        kwargs: dict = {"pred_contribs": True}
        try:
            best_iter = getattr(regressor, "best_iteration", None)
        except AttributeError:
            best_iter = None
        if best_iter is not None:
            kwargs["iteration_range"] = (0, int(best_iter) + 1)
        return np.asarray(
            booster.predict(DMatrix(arr), **kwargs),
            dtype=float,
        )
    raise TypeError(
        f"Regressor of type {type(regressor).__name__} does not support TreeSHAP contributions."
    )


def tree_feature_contributions(
    model,
    feature_dataframe: pd.DataFrame,
    source_features: list[str],
) -> pd.DataFrame:
    """Return TreeSHAP contributions grouped by original input feature.

    Supports XGBRegressor, CatBoostRegressor, WeightedEnsembleRegressor, and
    pipelines containing EducationalFeatureEngineer + ColumnTransformer.
    Exact additivity is preserved:
        grouped[source_features].sum(axis=1) + grouped['__baseline__'] == model.predict(X)
    """
    if feature_dataframe is None or feature_dataframe.empty:
        index = feature_dataframe.index if feature_dataframe is not None else None
        return pd.DataFrame(index=index)

    if not hasattr(model, "named_steps"):
        raise TypeError("The trained model must be an sklearn Pipeline.")

    preprocessor = model.named_steps.get("preprocessor")
    regressor = model.named_steps.get("regressor")
    if preprocessor is None or regressor is None:
        raise ValueError("The trained pipeline is missing preprocessing or regressor steps.")

    transformed = preprocessor.transform(feature_dataframe)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed_names = _get_transformed_feature_names(preprocessor)
    raw_contributions = _extract_raw_tree_contribs(regressor, transformed)

    if raw_contributions.ndim != 2 or raw_contributions.shape[1] != len(transformed_names) + 1:
        raise RuntimeError("Model returned an unexpected TreeSHAP contribution shape.")

    grouped = pd.DataFrame(
        0.0,
        index=feature_dataframe.index,
        columns=source_features,
    )
    ordered_sources = sorted(source_features, key=len, reverse=True)
    source_set = set(source_features)

    for position, transformed_name in enumerate(transformed_names):
        source_name = transformed_name.split("__", 1)[-1]

        # Map engineered pedagogical features proportionally back to their source columns
        if source_name in ENGINEERED_FEATURE_SOURCES:
            parents = [p for p in ENGINEERED_FEATURE_SOURCES[source_name] if p in source_set]
            if parents:
                share = 1.0 / len(parents)
                for parent in parents:
                    grouped[parent] += raw_contributions[:, position] * share
                continue

        matched_source = next(
            (
                source
                for source in ordered_sources
                if source_name == source or source_name.startswith(source + "_")
            ),
            None,
        )
        if matched_source is None:
            raise RuntimeError(
                f"Cannot map transformed feature '{transformed_name}' "
                "back to its source column."
            )
        grouped[matched_source] += raw_contributions[:, position]

    grouped["__baseline__"] = raw_contributions[:, -1]
    predictions = np.asarray(model.predict(feature_dataframe), dtype=float).reshape(-1)
    reconstructed = grouped[source_features].sum(axis=1).to_numpy(dtype=float) + grouped[
        "__baseline__"
    ].to_numpy(dtype=float)
    if not np.allclose(reconstructed, predictions, atol=1e-3, rtol=1e-3):
        raise RuntimeError(
            "TreeSHAP feature contributions do not sum back to the model predictions."
        )

    return grouped
