from __future__ import annotations

import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from xgboost import DMatrix, XGBRegressor


class WeightedEnsembleRegressor(BaseEstimator, RegressorMixin):
    """Blend XGBRegressor and CatBoostRegressor with OOF-calibrated weights and exact TreeSHAP."""

    def __init__(
        self,
        xgb_params: dict | None = None,
        cat_params: dict | None = None,
        weight_xgb: float = 0.5,
        early_stopping_rounds: int = 0,
        random_state: int = 42,
    ):
        self.xgb_params = xgb_params
        self.cat_params = cat_params
        self.weight_xgb = float(weight_xgb)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.random_state = int(random_state)

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)

        xgb_cfg = {
            "objective": "reg:squarederror",
            "n_estimators": 600,
            "learning_rate": 0.04,
            "max_depth": 4,
            "min_child_weight": 1,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.01,
            "reg_lambda": 1.0,
            "random_state": self.random_state,
            "n_jobs": -1,
            "tree_method": "hist",
            "eval_metric": "rmse",
        }
        if self.xgb_params:
            xgb_cfg.update(self.xgb_params)

        cat_cfg = {
            "iterations": 800,
            "learning_rate": 0.045,
            "depth": 5,
            "loss_function": "RMSE",
            "l2_leaf_reg": 2.0,
            "random_seed": self.random_state,
            "thread_count": -1,
            "verbose": False,
            "allow_writing_files": False,
        }
        if self.cat_params:
            cat_cfg.update(self.cat_params)

        use_es = self.early_stopping_rounds > 0 and len(y_arr) >= 60
        if use_es:
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_arr, y_arr, test_size=0.12, random_state=self.random_state, shuffle=True
            )
            xgb_cfg["early_stopping_rounds"] = self.early_stopping_rounds
            self.xgb_model_ = XGBRegressor(**xgb_cfg)
            self.xgb_model_.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

            cat_cfg["early_stopping_rounds"] = self.early_stopping_rounds
            self.cat_model_ = CatBoostRegressor(**cat_cfg)
            self.cat_model_.fit(X_fit, y_fit, eval_set=(X_val, y_val), verbose=False)
        else:
            self.xgb_model_ = XGBRegressor(**xgb_cfg)
            self.xgb_model_.fit(X_arr, y_arr)

            self.cat_model_ = CatBoostRegressor(**cat_cfg)
            self.cat_model_.fit(X_arr, y_arr)

        self.w_xgb_ = float(np.clip(self.weight_xgb, 0.0, 1.0))
        self.w_cat_ = 1.0 - self.w_xgb_
        return self

    def predict(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        pred_xgb = np.asarray(self.xgb_model_.predict(X_arr), dtype=float).reshape(-1)
        pred_cat = np.asarray(self.cat_model_.predict(X_arr), dtype=float).reshape(-1)
        return self.w_xgb_ * pred_xgb + self.w_cat_ * pred_cat

    def predict_shap_contribs(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        xgb_kwargs: dict = {"pred_contribs": True}
        try:
            best_iter = getattr(self.xgb_model_, "best_iteration", None)
        except AttributeError:
            best_iter = None
        if best_iter is not None:
            xgb_kwargs["iteration_range"] = (0, int(best_iter) + 1)
        shap_xgb = np.asarray(
            self.xgb_model_.get_booster().predict(DMatrix(X_arr), **xgb_kwargs),
            dtype=float,
        )
        shap_cat = np.asarray(
            self.cat_model_.get_feature_importance(Pool(X_arr), type="ShapValues"),
            dtype=float,
        )
        return self.w_xgb_ * shap_xgb + self.w_cat_ * shap_cat


def find_optimal_blend_weight(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Find optimal weight w in [0, 1] minimizing MSE of w*pred_a + (1-w)*pred_b."""
    diff = np.asarray(pred_a, dtype=float) - np.asarray(pred_b, dtype=float)
    denom = float(np.dot(diff, diff))
    if denom <= 1e-12:
        return 0.5
    residual_b = np.asarray(y_true, dtype=float) - np.asarray(pred_b, dtype=float)
    w = float(np.dot(residual_b, diff) / denom)
    return float(np.clip(w, 0.0, 1.0))
