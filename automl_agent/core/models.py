"""бустинги с одним интерфейсом"""

import numpy as np
import pandas as pd

from automl_agent.core.preprocessing import cat_columns
from automl_agent.core.utils import n_jobs

EARLY_STOP = 200

# эти параметры ставим сами, от LLM выкидываем
RESERVED = {"n_jobs", "nthread", "num_threads", "thread_count", "verbose", "verbosity", "silent", "random_state",
            "random_seed", "seed", "tree_method", "enable_categorical", "early_stopping_rounds",
            "allow_writing_files", "device", "task_type", "gpu_id", "callbacks", "eval_set", "cat_features"}

DEFAULTS = {
    "lgbm": {"n_estimators": 5000, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20,
             "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "xgb": {"n_estimators": 5000, "learning_rate": 0.05, "max_depth": 7, "subsample": 0.8,
            "colsample_bytree": 0.8, "min_child_weight": 1, "reg_lambda": 1.0, "max_cat_to_onehot": 1},
    "catboost": {"iterations": 4000, "learning_rate": 0.08, "depth": 7, "l2_leaf_reg": 3.0},
}


def sample_weights(y: np.ndarray, mode: str | None) -> np.ndarray | None:
    if not mode:
        return None
    counts = np.bincount(y)
    w = len(y) / (len(counts) * np.maximum(counts, 1))
    if mode == "sqrt":
        w = np.sqrt(w)
    return w[y]


def _to_catboost(X: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    if not cats:
        return X
    X = X.copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


class Model:
    def __init__(self, name: str, params: dict, task_type: str, n_classes: int | None, seed: int = 42):
        self.name = name
        self.seed = int(seed)
        params = {k: v for k, v in (params or {}).items() if k not in RESERVED}
        self.params = {**DEFAULTS[name], **params}
        self.task_type = task_type
        self.n_classes = n_classes
        self.model = None
        self.best_iter = None

    def fit(self, X, y, w=None, X_val=None, y_val=None, n_iter: int | None = None):
        p = dict(self.params)
        clf = self.task_type == "classification"
        if self.name == "lgbm":
            import lightgbm as lgb
            if n_iter:
                p["n_estimators"] = n_iter
            cls = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
            self.model = cls(**p, n_jobs=n_jobs(), verbose=-1, random_state=self.seed)
            kw = {}
            if X_val is not None and not n_iter:
                kw = {"eval_set": [(X_val, y_val)],
                      "callbacks": [lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(0)]}
            self.model.fit(X, y, sample_weight=w, **kw)
            self.best_iter = int(self.model.best_iteration_ or p["n_estimators"]) if kw else p["n_estimators"]
        elif self.name == "xgb":
            import xgboost as xgb
            if n_iter:
                p["n_estimators"] = n_iter
            cls = xgb.XGBClassifier if clf else xgb.XGBRegressor
            es = EARLY_STOP if (X_val is not None and not n_iter) else None
            self.model = cls(**p, tree_method="hist", enable_categorical=True, n_jobs=n_jobs(),
                             early_stopping_rounds=es, random_state=self.seed)
            kw = {"eval_set": [(X_val, y_val)], "verbose": False} if es else {}
            self.model.fit(X, y, sample_weight=w, **kw)
            self.best_iter = int(self.model.best_iteration + 1) if es else p["n_estimators"]
        elif self.name == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor
            cats = cat_columns(X)
            self.cats = cats
            if n_iter:
                p["iterations"] = n_iter
            cls = CatBoostClassifier if clf else CatBoostRegressor
            extra = {}
            if clf and self.n_classes and self.n_classes > 2:
                extra["loss_function"] = "MultiClass"
            self.model = cls(**p, **extra, thread_count=n_jobs(), random_seed=self.seed, verbose=0,
                             allow_writing_files=False)
            kw = {}
            if X_val is not None and not n_iter:
                kw = {"eval_set": (_to_catboost(X_val, cats), y_val), "early_stopping_rounds": EARLY_STOP}
            self.model.fit(_to_catboost(X, cats), y, sample_weight=w, cat_features=cats, **kw)
            self.best_iter = int(self.model.get_best_iteration() + 1) if kw else p["iterations"]
        else:
            raise ValueError(f"Неизвестная модель {self.name}")
        return self

    def predict(self, X) -> np.ndarray:
        if self.name == "catboost":
            X = _to_catboost(X, self.cats)
        if self.task_type == "classification":
            proba = self.model.predict_proba(X)
            if proba.shape[1] < self.n_classes:  # в фолде не оказалось каких-то классов
                full = np.zeros((len(X), self.n_classes))
                full[:, self.model.classes_.astype(int)] = proba
                proba = full
            return proba
        return self.model.predict(X)

    def importances(self, columns) -> dict:
        try:
            if self.name == "catboost":
                imp = self.model.get_feature_importance()
            else:
                imp = self.model.feature_importances_
            s = pd.Series(imp, index=columns).sort_values(ascending=False)
            s = s / max(s.sum(), 1e-12)
            return {k: round(float(v), 4) for k, v in s.head(30).items()}
        except Exception:
            return {}
