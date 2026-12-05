"""хелперы для кода агентов: данные, фолды, cv_fit, сохранение OOF и сабмита"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.core import metrics as M
from automl_agent.core.utils import SERVICE_DIRS

TASK_DIR = Path(os.environ.get("AGENT_TASK_DIR", ".")).resolve()
PRED_DIR = Path(os.environ.get("AGENT_PRED_DIR", TASK_DIR / "mas_work" / "preds"))
METRICS = sorted(M.METRICS)  # + 'custom' от аналитика


def n_jobs() -> int:
    """сколько потоков можно взять"""
    return int(os.environ.get("AGENT_N_JOBS", os.cpu_count() or 4))


def find(name: str) -> Path:
    """найти файл задачи по имени или маске"""
    direct = TASK_DIR / name
    if direct.is_file():
        return direct
    hits = [p for p in TASK_DIR.rglob(name) if p.is_file() and not SERVICE_DIRS & set(p.parts)]
    if not hits:
        raise FileNotFoundError(f"{name} не найден в {TASK_DIR}")
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))[0]


def load(name: str, **kw) -> pd.DataFrame:
    """прочитать таблицу (csv/parquet/json/xlsx)"""
    p = find(name)
    suf = p.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(p, **kw)
    if suf in (".tsv", ".tab"):
        return pd.read_csv(p, sep="\t", low_memory=False, **kw)
    if suf == ".json":
        return pd.read_json(p, **kw)
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(p, **kw)
    return pd.read_csv(p, low_memory=False, **kw)


def sample_submission() -> pd.DataFrame | None:
    for pat in ("sample_submission*.csv", "*sample*.csv", "*submission*.csv"):
        try:
            p = find(pat)
        except FileNotFoundError:
            continue
        if p.name != "submission.csv":
            return pd.read_csv(p)
    return None


def _custom():
    """кастомная метрика от аналитика"""
    path = Path(os.environ.get("AGENT_METRIC_PATH") or PRED_DIR.parent / "metric.py")
    ns: dict = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    meta = path.with_suffix(".json")
    gib = json.loads(meta.read_text())["greater_is_better"] if meta.exists() else True
    return ns["metric"], gib


def score(metric: str, y_true, y_pred, sample_weight=None) -> float:
    """посчитать метрику (из реестра или custom)"""
    if metric == "custom":
        return float(_custom()[0](np.asarray(y_true), np.asarray(y_pred)))
    if np.ndim(y_true) == 2:
        yt, yp = np.asarray(y_true), np.asarray(y_pred)
        return float(np.mean([score(metric, yt[:, j], yp[:, j], sample_weight) for j in range(yt.shape[1])]))
    y_pred = np.asarray(y_pred)
    if M.METRICS[metric][2] == "classification":
        y_true = np.asarray(y_true)
        if y_pred.ndim == 1:
            classes = np.unique(y_true)
            if np.issubdtype(y_pred.dtype, np.floating) and len(classes) == 2 and not M.uses_labels(metric):
                y_pred = np.c_[1 - y_pred, y_pred]
                y_true = np.searchsorted(classes, y_true)
            else:  # метки -> one-hot
                idx = {c: i for i, c in enumerate(np.unique(np.r_[y_true, y_pred]))}
                y_true = np.array([idx[v] for v in y_true])
                y_pred = np.eye(len(idx))[[idx[v] for v in y_pred]]
        elif not (np.issubdtype(y_true.dtype, np.integer) and y_true.min() >= 0 and y_true.max() < y_pred.shape[1]):
            y_true = np.searchsorted(np.unique(y_true), y_true)  # метки -> коды классов
    return M.score(metric, y_true, y_pred, sample_weight)


def greater_is_better(metric: str) -> bool:
    return _custom()[1] if metric == "custom" else M.greater_is_better(metric)


def make_folds_spec(train: pd.DataFrame, test: pd.DataFrame | None, target, task_type: str,
                    id_col: str | None = None, time_col: str | None = None, group_col: str | None = None,
                    scheme: str = "auto", n_splits: int = 5) -> tuple[list, str]:
    """фолды по схеме: time / group / stratified / kfold / auto"""
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    from automl_agent.core.profiler import make_folds, time_folds
    targets = [t.strip() for t in target.split(",")] if isinstance(target, str) else list(target)
    target, multi = targets[0], len(targets) > 1  # несколько таргетов — без стратификации
    clf = task_type == "classification" and not multi
    y = train[target]
    codes = pd.factorize(y)[0] if clf else (y.to_numpy() if pd.api.types.is_numeric_dtype(y) else pd.factorize(y)[0])
    if clf:
        n_splits = int(min(n_splits, max(2, np.bincount(codes[codes >= 0]).min())))
    if time_col and time_col in train.columns and scheme in ("auto", "time"):
        folds = time_folds(train[time_col])
        if folds:
            return folds, f"time split by `{time_col}`: {len(folds)} expanding-window folds (validate on latest periods)"
    if group_col and group_col in train.columns and scheme in ("auto", "group"):
        groups = train[group_col].astype(str).to_numpy()
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=42) if clf else GroupKFold(n_splits)
        return list(splitter.split(train, codes, groups)), f"{type(splitter).__name__}({n_splits}) by `{group_col}`"
    if scheme == "stratified" and clf:
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=42).split(train, codes)), \
            f"StratifiedKFold({n_splits})"
    if scheme == "kfold" or multi:
        return list(KFold(n_splits, shuffle=True, random_state=42).split(train)), f"KFold({n_splits})"
    task = {"id_col": id_col if id_col in train.columns else None, "target": target,
            "task_type": "classification" if clf else "regression"}
    folds, info = make_folds(train, test if test is not None else train.iloc[:0], task, codes)
    return folds, info["description"]


def cv_folds(train: pd.DataFrame | None = None, test: pd.DataFrame | None = None, target: str | None = None,
             task_type: str | None = None, id_col: str | None = None) -> tuple[list, str]:
    """общие фолды каркаса, одни на всех"""
    path = os.environ.get("AGENT_CV_FOLDS")
    if path and Path(path).exists():
        with open(path, "rb") as f:
            d = pickle.load(f)
        if train is not None and len(train) != d["n"]:
            raise ValueError(f"фолды каркаса построены для таблицы обучения `{d['train_table']}` из {d['n']} строк, "
                             f"а у вас {len(train)}: сохраните исходные строки и их порядок (джойны — через merge "
                             f"с how='left' и проверкой числа строк)")
        return d["folds"], d["desc"]
    if train is None or target is None or task_type is None:
        raise ValueError("фолдов каркаса нет: передайте train, test, target, task_type")
    return make_folds_spec(train, test, target, task_type, id_col)


def _name(name: str | None) -> str:
    return name or Path(sys.argv[0]).stem


def save_predictions(pred: pd.DataFrame, name: str | None = None) -> Path:
    """проверить формат по sample_submission и сохранить"""
    sample = sample_submission()
    pred = pred.copy()
    if sample is not None:
        missing = [c for c in sample.columns if c not in pred.columns]
        if missing:
            raise ValueError(f"в предсказаниях нет колонок {missing}; нужны ровно {list(sample.columns)}")
        pred = pred[list(sample.columns)]
        id_col = sample.columns[0]
        if len(pred) != len(sample):
            raise ValueError(f"строк {len(pred)}, а в sample_submission {len(sample)}")
        if pred[id_col].duplicated().any():
            raise ValueError("дубликаты id в предсказаниях")
        if set(pred[id_col]) == set(sample[id_col]):
            pred = pred.set_index(id_col).loc[sample[id_col]].reset_index()
        else:
            raise ValueError(f"id в предсказаниях не совпадают с id в sample_submission (колонка {id_col})")
    if pred.isna().any().any():
        raise ValueError(f"пропуски в колонках {pred.columns[pred.isna().any()].tolist()}")
    num = pred.select_dtypes("number")
    if len(num.columns) and not np.isfinite(num.to_numpy(dtype=float)).all():
        raise ValueError("inf в предсказаниях")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{_name(name)}.csv"
    pred.to_csv(path, index=False)
    print(f"PREDICTIONS_SAVED={path}", flush=True)
    return path


def save_oof(oof, name: str | None = None) -> Path:
    """сохранить OOF (все строки train в исходном порядке)"""
    arr = np.asarray(oof.values if isinstance(oof, (pd.DataFrame, pd.Series)) else oof)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{_name(name)}_oof.npy"
    np.save(path, arr, allow_pickle=True)
    print(f"OOF_SAVED={path}", flush=True)
    return path


def save_test_proba(proba, ids, name: str | None = None) -> Path:
    """сохранить вероятности на test, нужны для ансамбля"""
    proba = np.asarray(proba, dtype=float)
    sample = sample_submission()
    if sample is not None:
        order = pd.Series(np.arange(len(ids)), index=pd.Index(np.asarray(ids)))
        proba = proba[order.loc[sample[sample.columns[0]]].to_numpy()]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{_name(name)}_test_proba.npy"
    np.save(path, proba)
    print(f"TEST_PROBA_SAVED={path}", flush=True)
    return path


def report(validation_score: float, **extra) -> None:
    """самооценка, просто для журнала"""
    print("VALIDATION_SCORE=" + json.dumps({"score": float(validation_score), **extra}, default=str), flush=True)


def prepare(df: pd.DataFrame, drop: tuple | list = ()) -> pd.DataFrame:
    """матрица фичей для бустингов, делать на train+test"""
    from automl_agent.core.preprocessing import base_prepare
    return base_prepare(df, list(drop))


def adversarial_check(train: pd.DataFrame, test: pd.DataFrame, cols: list | None = None) -> dict:
    """насколько test отличается от train"""
    from automl_agent.core.profiler import adversarial_validation
    cols = [c for c in (cols or train.columns) if c in test.columns]
    return adversarial_validation(train, test, set(train.columns) - set(cols))


def entity_history(df: pd.DataFrame, key_cols: list, time_col: str, target: str) -> pd.DataFrame:
    """история таргета сущности, только из прошлого. вызывать на каждый фолд"""
    from automl_agent.core.preprocessing import compile_fe
    from automl_agent.core.profiler import entity_history_code
    return compile_fe(entity_history_code(list(key_cols), time_col, target))(df.copy())


def tune_class_scales(oof_proba, y_true, metric: str = "f1_macro") -> np.ndarray:
    """подобрать множители классов по OOF"""
    from automl_agent.core.ensemble import fit_class_scales
    y = np.searchsorted(np.unique(y_true), np.asarray(y_true))
    return fit_class_scales(np.asarray(oof_proba, dtype=float), y, metric)


def harness_info() -> dict:
    """что каркас знает о задаче"""
    path = os.environ.get("AGENT_CV_FOLDS")
    if path and Path(path).exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def _as_matrix(X: pd.DataFrame, X_test: pd.DataFrame):
    """общая предобработка train+test"""
    from automl_agent.core.preprocessing import base_prepare
    both = base_prepare(pd.concat([X, X_test], ignore_index=True), [])
    return both.iloc[:len(X)].reset_index(drop=True), both.iloc[len(X):].reset_index(drop=True)


def _sk_matrix(A: pd.DataFrame, med=None):
    """для sklearn: категории в коды, пропуски в медиану"""
    A = A.copy()
    for c in A.columns:
        if isinstance(A[c].dtype, pd.CategoricalDtype):
            A[c] = A[c].cat.codes.astype(float)
    A = A.astype(float)
    med = A.median() if med is None else med
    return A.fillna(med).fillna(0.0).to_numpy(), med


class _Sk:
    """sklearn-модель с интерфейсом как у core.models.Model"""
    def __init__(self, est, task, n_classes):
        from sklearn.base import clone
        self.est, self.task, self.k, self.best_iter = clone(est), task, n_classes, None

    def fit(self, X, y, w=None, X_val=None, y_val=None, n_iter=None):
        A, self.med = _sk_matrix(X)
        try:
            self.est.fit(A, y, sample_weight=w)
        except TypeError:
            self.est.fit(A, y)
        return self

    def predict(self, X):
        A, _ = _sk_matrix(X, self.med)
        if self.task != "classification":
            return self.est.predict(A)
        p = self.est.predict_proba(A)
        full = np.zeros((len(A), self.k))
        full[:, np.asarray(self.est.classes_, dtype=int)] = p
        return full


def cv_fit(X, y, X_test=None, model="lgbm", params: dict | None = None, task: str | None = None, folds=None,
           target_transform: str | None = None, class_weight: str | None = None, seed: int = 42,
           refit_full: bool | None = None, smoke: bool = True):
    """CV на фолдах каркаса -> (oof, test_pred, info). X может быть функцией fit_idx -> (X, X_test)"""
    import time as _time

    from automl_agent.core.models import Model, sample_weights
    t0 = _time.time()
    meta = harness_info()
    y = np.asarray(y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y)
    if y.ndim == 2 and y.shape[1] > 1:  # несколько таргетов — учим по колонке
        parts = [cv_fit(X, y[:, j], X_test, model, params, task or "regression", folds, target_transform,
                        class_weight, seed, refit_full, smoke and j == 0) for j in range(y.shape[1])]
        info = {**parts[0][2], "score": None, "seconds": round(_time.time() - t0, 1), "y": y}
        return np.column_stack([p[0] for p in parts]), np.column_stack([p[1] for p in parts]), info
    y = y.reshape(-1)
    labeled = pd.notna(y)
    if task is None:
        task = meta.get("task") or ("classification" if (y.dtype == object or len(np.unique(y[labeled])) <= 2)
                                    else "regression")
    clf = task == "classification"
    n = len(y)
    if folds is None:
        folds, _ = cv_folds(X if isinstance(X, pd.DataFrame) else pd.DataFrame(index=range(n)))
    covered = np.zeros(n, bool)
    for _, va in folds:
        covered[va] = True
    if refit_full is None:  # временной сплит: финальная модель на всём train
        refit_full = covered[labeled].mean() < 0.95
    classes, codes, k = None, None, None
    if clf:
        classes = np.unique(y[labeled])
        codes = np.full(n, -1)
        codes[labeled] = np.searchsorted(classes, y[labeled])
        k = len(classes)
        target = codes
    else:
        target = y.astype(float)
    log1p = target_transform == "log1p" and not clf and np.nanmin(target) > -1
    fwd = np.log1p if log1p else (lambda v: v)
    inv = np.expm1 if log1p else (lambda v: v)
    w_all = sample_weights(np.where(labeled, codes, 0), class_weight) if clf and class_weight else None

    def feats(fit_idx):
        Xa, Xt = X(fit_idx) if callable(X) else (X, X_test)
        if Xt is None:
            raise ValueError("cv_fit: нет признаков test (X_test=None)")
        if len(Xa) != n:
            raise ValueError(f"cv_fit: в X {len(Xa)} строк, а в таблице обучения {n} — сохраните строки и их порядок")
        miss, extra = [c for c in Xa.columns if c not in Xt.columns], [c for c in Xt.columns if c not in Xa.columns]
        if miss or extra:  # иначе concat молча забьёт пропусками
            raise ValueError(f"cv_fit: признаки train и test не совпадают — нет в test: {miss[:10]}, "
                             f"нет в train: {extra[:10]}")
        return _as_matrix(Xa.reset_index(drop=True), Xt[list(Xa.columns)].reset_index(drop=True))

    # шаг крупнее, чем в конвейере — агенту важнее быстро
    fast = {"lgbm": {"learning_rate": 0.08}, "xgb": {"learning_rate": 0.1}, "catboost": {"learning_rate": 0.1}}

    def new_model():
        if isinstance(model, str):
            return Model(model, {**fast.get(model, {}), **(params or {})}, "classification" if clf else "regression",
                         k, seed)
        return _Sk(model, "classification" if clf else "regression", k)

    static = None if callable(X) else feats(None)
    if smoke:  # быстрый прогон на подвыборке, чтобы ошибки вылезли сразу
        tr0, va0 = folds[0]
        tr0, va0 = tr0[labeled[tr0]][:2000], va0[labeled[va0]][:500]
        A, At = static or feats(folds[0][0][labeled[folds[0][0]]])
        try:
            m = new_model()
            m.fit(A.iloc[tr0], fwd(target[tr0]), None if w_all is None else w_all[tr0], n_iter=20)
            pv, pt = m.predict(A.iloc[va0]), m.predict(At.iloc[:500])
            assert np.isfinite(np.asarray(pv, dtype=float)).all() and np.isfinite(np.asarray(pt, dtype=float)).all(), \
                "NaN/inf в предсказаниях"
        except Exception as e:
            raise RuntimeError(f"cv_fit: пробный запуск на подвыборке не прошёл — {type(e).__name__}: {e}") from e
    oof = np.full((n, k) if clf else n, np.nan)
    test_pred, best_iters, fold_scores = None, [], []
    for i, (tr, va) in enumerate(folds):
        tr, va = tr[labeled[tr]], va[labeled[va]]
        A, At = static or feats(tr)
        m = new_model().fit(A.iloc[tr], fwd(target[tr]), None if w_all is None else w_all[tr],
                            A.iloc[va], fwd(target[va]))
        p = m.predict(A.iloc[va])
        oof[va] = p if clf else inv(p)
        best_iters.append(m.best_iter)
        if meta.get("metric"):
            try:
                yt = y[va] if (not clf or meta["metric"] == "custom") else codes[va]
                fold_scores.append(round(score(meta["metric"], yt, oof[va]), 5))
            except Exception:  # метрика могла хотеть другой формат, не страшно
                pass
        if not refit_full:
            pt = m.predict(At)
            pt = pt if clf else inv(pt)
            test_pred = pt / len(folds) if test_pred is None else test_pred + pt / len(folds)
        print(f"cv_fit fold {i}: best_iter={m.best_iter}" + (f" score={fold_scores[-1]}" if fold_scores else ""),
              flush=True)
    if refit_full:
        fit_idx = np.where(labeled)[0]
        A, At = static or feats(fit_idx)
        its = [b for b in best_iters if b]
        m = new_model().fit(A.iloc[fit_idx], fwd(target[fit_idx]), None if w_all is None else w_all[fit_idx],
                            n_iter=max(20, int(np.mean(its) * 1.15)) if its else None)
        pt = m.predict(At)
        test_pred = pt if clf else inv(pt)
    rows = ~(np.isnan(oof) if oof.ndim == 1 else np.isnan(oof).any(1))
    cv_score = None
    if meta.get("metric"):
        try:
            yt = y[rows] if (not clf or meta["metric"] == "custom") else codes[rows]
            cv_score = float(score(meta["metric"], yt, oof[rows]))
        except Exception:
            cv_score = None
    info = {"task": task, "classes": classes, "y": y, "codes": codes, "score": cv_score, "fold_scores": fold_scores,
            "best_iters": best_iters, "refit_full": bool(refit_full), "seconds": round(_time.time() - t0, 1)}
    print(f"cv_fit done: score={cv_score} folds={fold_scores} {info['seconds']}s", flush=True)
    return oof, np.asarray(test_pred), info


def finish(oof, test_pred, test_ids, info: dict, name: str | None = None) -> Path:
    """сохранить всё разом: OOF, скор, вероятности и сабмит"""
    meta = harness_info()
    info = dict(info or {})
    if "task" not in info:  # info не из cv_fit — берём у каркаса
        info["task"] = meta.get("task") or ("classification" if np.ndim(test_pred) == 2 else "regression")
    if info["task"] == "classification" and info.get("classes") is None:
        info["classes"] = meta.get("classes")
    metric, y, classes = meta.get("metric"), info.get("y"), info.get("classes")
    if info["task"] == "classification" and classes is None:
        raise ValueError("kit.finish: неизвестны классы — передайте info из kit.cv_fit или info={'classes': [...]}")
    classes = np.asarray(classes)
    oof, test_pred = np.asarray(oof), np.asarray(test_pred)
    test_ids = np.asarray(test_ids.values if isinstance(test_ids, pd.Series) else test_ids)
    save_oof(oof, name)
    rows = ~(np.isnan(oof) if oof.ndim == 1 else np.isnan(oof).any(1))
    sc = info.get("score")
    codes = info.get("codes")
    if sc is None and metric and y is not None:
        try:
            sc = score(metric, y[rows] if codes is None or metric == "custom" else codes[rows], oof[rows])
        except Exception:
            sc = None
    report(float("nan") if sc is None else sc)
    sample = sample_submission()
    if sample is None:
        raise ValueError("нет sample_submission — соберите DataFrame сабмита сами и вызовите kit.save_predictions")
    id_col, cols = sample.columns[0], list(sample.columns[1:])
    sub = pd.DataFrame({id_col: test_ids})
    if info.get("task") != "classification":
        vals = test_pred.reshape(len(test_ids), -1)
        for j, c in enumerate(cols):
            sub[c] = vals[:, j]
        return save_predictions(sub, name)
    save_test_proba(test_pred, test_ids, name)
    label_metric = (metric in M.METRICS and M.uses_labels(metric)) if metric != "custom" else \
        not pd.api.types.is_float_dtype(sample[cols[0]])
    if len(cols) > 1:  # вероятности по классам
        by = {str(c): i for i, c in enumerate(classes)}
        for c in cols:
            sub[c] = test_pred[:, by[str(c)]] if str(c) in by else 0.0
    elif label_metric or len(classes) > 2:  # метки (с множителями под F1/accuracy)
        p = test_pred
        if label_metric and metric in M.METRICS and codes is not None:
            from automl_agent.core.ensemble import honest_scales
            p = test_pred * honest_scales(oof[rows], codes[rows], metric)
        sub[cols[0]] = classes[p.argmax(1)]
    else:  # бинарка: вероятность класса 1
        sub[cols[0]] = test_pred[:, 1]
    return save_predictions(sub, name)
