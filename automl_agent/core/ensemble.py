"""ансамбль по OOF и множители классов"""

import numpy as np

from automl_agent.core import metrics as M


def caruana(oofs: list[np.ndarray], y: np.ndarray, metric: str, n_iter: int = 40) -> np.ndarray:
    """жадно добавляем модели, пока OOF растёт"""
    k = len(oofs)
    scores = [M.score(metric, y, o) for o in oofs]
    best_i = int(np.argmax(scores) if M.greater_is_better(metric) else np.argmin(scores))
    counts = np.zeros(k)
    counts[best_i] = 1
    cur = oofs[best_i].copy()
    cur_score = scores[best_i]
    for step in range(1, n_iter):
        cand = [(M.score(metric, y, (cur * step + o) / (step + 1)), i) for i, o in enumerate(oofs)]
        s, i = max(cand) if M.greater_is_better(metric) else min(cand)
        if not M.is_better(s, cur_score, metric, 1e-12):
            break
        cur = (cur * step + oofs[i]) / (step + 1)
        cur_score = s
        counts[i] += 1
    return counts / counts.sum()


def _fast_score(metric: str, y: np.ndarray, proba: np.ndarray) -> float:
    """быстрые F1/accuracy через confusion matrix, sklearn тут медленный"""
    k = proba.shape[1]
    if metric not in ("f1_macro", "accuracy", "f1_micro", "balanced_accuracy") and not (metric == "f1" and k > 2):
        return M.score(metric, y, proba)
    pred = proba.argmax(1)
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    if metric in ("accuracy", "f1_micro"):
        return float(tp.sum() / max(cm.sum(), 1))
    if metric == "balanced_accuracy":
        support = cm.sum(1)
        return float(np.mean(tp[support > 0] / support[support > 0]))
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def fit_class_scales(proba: np.ndarray, y: np.ndarray, metric: str, passes: int = 3) -> np.ndarray:
    """подбор множителей классов под метрику (как пороги)"""
    k = proba.shape[1]
    w = np.ones(k)
    grid = np.exp(np.linspace(-2.5, 2.5, 41))
    best = _fast_score(metric, y, proba)
    for _ in range(passes):
        improved = False
        for c in range(k):
            for g in grid:
                w2 = w.copy()
                w2[c] = g
                s = _fast_score(metric, y, proba * w2)
                if M.is_better(s, best, metric, 1e-7):
                    best, w, improved = s, w2, True
        if not improved:
            break
    return w


def scales_cv_gain(proba: np.ndarray, y: np.ndarray, metric: str, seed: int = 0) -> float:
    """подбираем на одной половине OOF, меряем на другой"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    sign = 1 if M.greater_is_better(metric) else -1
    gains = []
    for a, b in (halves, halves[::-1]):
        w = fit_class_scales(proba[a], y[a], metric, passes=2)
        gains.append(sign * (_fast_score(metric, y[b], proba[b] * w) - _fast_score(metric, y[b], proba[b])))
    return float(np.mean(gains))


def honest_scales(proba: np.ndarray, y: np.ndarray, metric: str) -> np.ndarray:
    """множители только если реально помогают на отложенной половине"""
    if scales_cv_gain(proba, y, metric) <= 0:
        return np.ones(proba.shape[1])
    return fit_class_scales(proba, y, metric)


def finalize(exps: list[dict], y: np.ndarray, mask: np.ndarray, profile: dict) -> tuple[np.ndarray, dict, np.ndarray]:
    """смешать эксперименты в финальный прогноз"""
    metric = profile["metric"]
    oofs = [e["oof"][mask] for e in exps]
    yy = y[mask]
    weights = caruana(oofs, yy, metric) if len(exps) > 1 else np.array([1.0])
    oof = sum(w * o for w, o in zip(weights, oofs))
    test = sum(w * e["test"] for w, e in zip(weights, exps))
    report = {"weights": {e["id"]: round(float(w), 3) for e, w in zip(exps, weights) if w > 0},
              "ensemble_oof": M.score(metric, yy, oof)}
    if profile["task_type"] == "classification":
        test = test / np.clip(test.sum(1, keepdims=True), 1e-12, None)
    raw = np.array(test, copy=True)
    if profile["task_type"] == "classification" and M.uses_labels(metric):
        scales = honest_scales(oof, yy, metric)
        report["class_scales"] = [round(float(s), 3) for s in scales]
        report["postprocessed_oof"] = _fast_score(metric, yy, oof * scales)
        test = test * scales
    if profile["task_type"] == "regression":
        test = np.clip(test, float(np.min(y)), float(np.max(y)))
        if metric == "rmsle":
            test = np.clip(test, 0, None)
    return test, report, raw
