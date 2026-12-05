"""метрики. регрессия — вектор, классификация — вероятности (n, K)"""

import os
import re

import numpy as np
from sklearn import metrics as skm

# name -> (greater_is_better, uses_labels, task)
METRICS = {
    "rmse": (False, False, "regression"),
    "mse": (False, False, "regression"),
    "mae": (False, False, "regression"),
    "rmsle": (False, False, "regression"),
    "mape": (False, False, "regression"),
    "r2": (True, False, "regression"),
    "accuracy": (True, True, "classification"),
    "f1_macro": (True, True, "classification"),
    "f1_weighted": (True, True, "classification"),
    "f1_micro": (True, True, "classification"),
    "f1": (True, True, "classification"),
    "balanced_accuracy": (True, True, "classification"),
    "mcc": (True, True, "classification"),
    "qwk": (True, True, "classification"),
    "roc_auc": (True, False, "classification"),
    "pr_auc": (True, False, "classification"),
    "logloss": (False, False, "classification"),
}

# сначала специфичные шаблоны, потом общие
_PATTERNS = [
    ("f1_macro", r"macro[\s\-_]*f1|f1[\s\-_]*macro|average\s*=\s*[\"']macro"),
    ("f1_weighted", r"weighted[\s\-_]*f1|f1[\s\-_]*weighted"),
    ("f1_micro", r"micro[\s\-_]*f1|f1[\s\-_]*micro"),
    ("qwk", r"quadratic\s*weighted\s*kappa|\bqwk\b|cohen.{0,10}kappa"),
    ("mcc", r"matthews|\bmcc\b"),
    ("balanced_accuracy", r"balanced[\s\-_]*accuracy"),
    ("pr_auc", r"pr[\s\-_]*auc|average[\s\-_]*precision"),
    ("roc_auc", r"roc[\s\-_]*auc|\bauc\b|gini|джини"),
    ("logloss", r"log[\s\-_]*loss|cross[\s\-_]*entropy|кросс-энтроп|логлосс"),
    ("rmsle", r"\brmsle\b"),
    ("rmse", r"\brmse\b|root\s+mean\s+squared"),
    ("mse", r"\bmse\b|mean\s+squared\s+error"),
    ("mape", r"\bmape\b|mean\s+absolute\s+percentage"),
    ("mae", r"\bmae\b|mean\s+absolute\s+error"),
    ("r2", r"\br2\b|r\^2|r²|коэффициент\s+детерминации"),
    ("f1", r"\bf1\b|f-?score|f-мера"),
    ("accuracy", r"\baccuracy\b|точност|доля\s+верных"),
]


def detect_metric(text: str) -> str | None:
    """угадываем метрику по тексту задачи"""
    low = text.lower()
    hits = []
    for prio, (name, pat) in enumerate(_PATTERNS):
        for m in re.finditer(pat, low):
            hits.append((m.start(), m.end(), prio, name))
    # «f1» внутри «macro f1» не считаем
    hits = [h for h in hits if not any(o[2] < h[2] and o[0] <= h[0] and h[1] <= o[1] for o in hits)]
    if not hits:
        return None
    anchors = [m.start() for m in re.finditer(r"метрик|metric|основн|оценива|score", low)]

    def key(hit):
        # берём упоминание ближе всего к слову «метрика»
        pos = hit[0]
        near = min((pos - a if pos >= a else 2 * (a - pos) for a in anchors), default=10**9)
        return (near > 80, near, pos)

    return sorted(hits, key=key)[0][3]


def greater_is_better(metric: str) -> bool:
    return METRICS[metric][0]


def uses_labels(metric: str) -> bool:
    return METRICS[metric][1]


def score(metric: str, y_true: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    """w — веса строк, можно None"""
    if metric in ("rmse", "mse", "mae", "rmsle", "mape", "r2"):
        p = np.asarray(pred, dtype=float).reshape(-1)
        y = np.asarray(y_true, dtype=float)
        wm = (lambda v: float(np.average(v, weights=w)))
        if metric == "rmse":
            return float(np.sqrt(wm((y - p) ** 2)))
        if metric == "mse":
            return wm((y - p) ** 2)
        if metric == "mae":
            return wm(np.abs(y - p))
        if metric == "rmsle":
            p = np.clip(p, 0, None)
            return float(np.sqrt(wm((np.log1p(y) - np.log1p(p)) ** 2)))
        if metric == "mape":
            return wm(np.abs(y - p) / np.clip(np.abs(y), 1e-9, None))
        return float(skm.r2_score(y, p, sample_weight=w))

    proba = np.asarray(pred, dtype=float)
    y = np.asarray(y_true).astype(int)
    k = proba.shape[1]
    labels = proba.argmax(1)
    sw = {"sample_weight": w}
    if metric == "accuracy":
        return float(skm.accuracy_score(y, labels, **sw))
    if metric == "f1_macro":
        return float(skm.f1_score(y, labels, average="macro", labels=np.arange(k), zero_division=0, **sw))
    if metric == "f1_weighted":
        return float(skm.f1_score(y, labels, average="weighted", zero_division=0, **sw))
    if metric == "f1_micro":
        return float(skm.f1_score(y, labels, average="micro", zero_division=0, **sw))
    if metric == "f1":
        if k == 2:  # какой класс положительный — см. f1_positive
            pos = int(os.environ.get("AGENT_F1_POS", "1"))
            return float(skm.f1_score(y, labels, pos_label=pos, zero_division=0, **sw))
        return float(skm.f1_score(y, labels, average="macro", zero_division=0, **sw))
    if metric == "balanced_accuracy":
        return float(skm.balanced_accuracy_score(y, labels, **sw))
    if metric == "mcc":
        return float(skm.matthews_corrcoef(y, labels, **sw))
    if metric == "qwk":
        return float(skm.cohen_kappa_score(y, labels, weights="quadratic", **sw))
    if metric == "roc_auc":
        if k == 2:
            return float(skm.roc_auc_score(y, proba[:, 1], **sw))
        return float(skm.roc_auc_score(y, proba, multi_class="ovr", labels=np.arange(k), **sw))
    if metric == "pr_auc":
        if k == 2:
            return float(skm.average_precision_score(y, proba[:, 1], **sw))
        onehot = np.eye(k)[y]
        return float(skm.average_precision_score(onehot, proba, average="macro", **sw))
    if metric == "logloss":
        p = np.clip(proba, 1e-15, 1)
        p = p / p.sum(1, keepdims=True)
        return float(skm.log_loss(y, p, labels=np.arange(k), **sw))
    raise ValueError(metric)


def is_better(a: float, b: float | None, metric: str, min_delta: float = 0.0) -> bool:
    if b is None or not np.isfinite(b):
        return np.isfinite(a)
    if not np.isfinite(a):
        return False
    return a > b + min_delta if greater_is_better(metric) else a < b - min_delta


def f1_positive(classes, codes) -> int | None:
    """для строковых меток положительный — редкий класс, для чисел как в sklearn"""
    if classes is None or len(classes) != 2:
        return None
    if all(isinstance(c, (bool, int, float, np.bool_, np.integer, np.floating)) for c in classes):
        return None
    counts = np.bincount(np.asarray(codes)[np.asarray(codes) >= 0].astype(int), minlength=2)
    return int(np.argmin(counts))
