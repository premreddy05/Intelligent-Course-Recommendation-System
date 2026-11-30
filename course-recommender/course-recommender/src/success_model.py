"""Predicts the grade a student is likely to get in a candidate course (XGBoost).

Falls back to sklearn's GradientBoostingRegressor if xgboost is not installed.
Pass probability is derived from the predicted grade and held-out residual spread.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split

from .features import GOOD_MARK, MODEL_FEATURES, PASS_MARK


def _new_regressor(seed: int):
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, random_state=seed, objective="reg:squarederror"), "xgboost"
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                                         subsample=0.8, random_state=seed), "sklearn-gbr"


class SuccessModel:
    def __init__(self, random_state: int = 42):
        self.seed = random_state
        self.model, self.backend = _new_regressor(random_state)
        self.sigma = 1.0

    def fit(self, table) -> "SuccessModel":
        X, y = table[MODEL_FEATURES], table["grade"].to_numpy(float)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=self.seed)
        probe, _ = _new_regressor(self.seed)
        probe.fit(Xtr, ytr)
        self.sigma = float(max(np.std(yva - probe.predict(Xva)), 0.3))   # honest spread estimate
        self.model.fit(X, y)
        return self

    def predict_grade(self, X) -> np.ndarray:
        return np.clip(self.model.predict(X[MODEL_FEATURES]), 0, 10)

    def pass_prob(self, X) -> np.ndarray:
        mu = self.predict_grade(X)
        return 1 - norm.cdf((PASS_MARK - mu) / self.sigma)

    def evaluate(self, table) -> dict:
        y, p = table["grade"].to_numpy(float), self.predict_grade(table)
        out = {"backend": self.backend, "MAE": float(mean_absolute_error(y, p)),
               "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "n": int(len(y))}
        lab = y >= GOOD_MARK
        out["AUC(grade>=7)"] = float(roc_auc_score(lab, p)) if 0 < lab.sum() < len(lab) else float("nan")
        return out
