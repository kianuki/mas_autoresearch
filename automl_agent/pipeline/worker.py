"""один эксперимент конвейера в отдельном процессе, таргет валидации скрыт от фичей"""

import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.core import metrics as M
from automl_agent.core.models import Model, sample_weights
from automl_agent.core.preprocessing import base_prepare, compile_fe
from automl_agent.core.utils import dump_json, load_json


def error_analysis(profile: dict, train: pd.DataFrame, y: np.ndarray, oof: np.ndarray, mask: np.ndarray) -> dict:
    out = {}
    if profile["task_type"] == "classification":
        from sklearn.metrics import confusion_matrix, f1_score
        classes = profile["classes"]
        k = len(classes)
        yt, yp = y[mask], oof[mask].argmax(1)
        f1s = f1_score(yt, yp, average=None, labels=np.arange(k), zero_division=0)
        out["per_class_f1"] = {str(classes[i]): round(float(f1s[i]), 4) for i in range(k)}
        cm = confusion_matrix(yt, yp, labels=np.arange(k))
        np.fill_diagonal(cm, 0)
        top = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:6], cm.shape))[0]
        out["top_confusions(true->pred:count)"] = [f"{classes[a]}->{classes[b]}:{cm[a, b]}" for a, b in top if cm[a, b]]
    else:
        err = (oof[mask] - y[mask]) ** 2
        seg = {}
        sub = train.iloc[np.where(mask)[0]]
        for c in train.columns:
            if c in (profile["target"], profile["id_col"]) or sub[c].nunique() > 60 or sub[c].nunique() < 2:
                continue
            g = pd.Series(err, index=sub.index).groupby(sub[c].astype(str))
            share = (g.sum() / err.sum()).sort_values(ascending=False).head(3)
            cnt = g.size()
            seg[c] = {k: f"{v:.0%} ошибки при {cnt[k] / len(sub):.0%} строк" for k, v in share.items()}
        top = sorted(seg.items(), key=lambda kv: -max(float(v.split('%')[0]) for v in kv[1].values()))[:4]
        out["error_concentration"] = dict(top)
        out["residual_mean"] = round(float((oof[mask] - y[mask]).mean()), 4)
    return out


def run(exp_dir: Path) -> None:
    t0 = time.time()
    spec = load_json(exp_dir / "spec.json")
    work = exp_dir.parent.parent
    profile = load_json(work / "profile.json")
    with open(work / "data.pkl", "rb") as f:
        data = pickle.load(f)
    with open(work / "folds.pkl", "rb") as f:
        folds = pickle.load(f)
    train, test, y = data["train"], data["test"], data["y"]
    target, id_col = profile["target"], profile["id_col"]
    task_type, metric = profile["task_type"], profile["metric"]
    n_classes = len(profile["classes"]) if profile.get("classes") else None
    n_tr = len(train)

    fe_code = spec.get("fe_code") or ""
    fe = compile_fe(fe_code)
    uses_target = bool(fe) and target in fe_code
    drop = [target, id_col] + list(spec.get("drop_cols") or [])
    test = test.copy()
    test[target] = np.nan
    df_all = pd.concat([train, test], ignore_index=True)

    def build(hidden_rows: np.ndarray | None) -> pd.DataFrame:
        d = df_all.copy()
        if hidden_rows is not None:
            d.loc[hidden_rows, target] = np.nan
        if fe is not None:
            d = fe(d)
            if not isinstance(d, pd.DataFrame) or len(d) != len(df_all):
                raise ValueError("add_features должна вернуть DataFrame той же длины и порядка строк")
            d = d.reset_index(drop=True)
        return base_prepare(d, drop)

    transform = spec.get("target_transform") or "none"
    if transform == "log1p" and (task_type != "regression" or y.min() <= -1):
        transform = "none"
    fwd = (lambda v: np.log1p(v)) if transform == "log1p" else (lambda v: v)
    inv = (lambda v: np.expm1(v)) if transform == "log1p" else (lambda v: v)
    w_all = sample_weights(y, spec.get("class_weight")) if task_type == "classification" else None

    shape = (n_tr, n_classes) if task_type == "classification" else (n_tr,)
    oof = np.full(shape, np.nan)
    test_pred = np.zeros((len(test), n_classes) if task_type == "classification" else len(test))
    X_static = None if uses_target else build(None)
    best_iters, fold_scores, imps = [], [], {}
    for tr, va in folds:
        X = build(np.setdiff1d(np.arange(n_tr), tr)) if uses_target else X_static
        model = Model(spec["model"], spec.get("params"), task_type, n_classes, spec.get("seed", 42))
        y_tr = fwd(y[tr]) if task_type == "regression" else y[tr]
        y_va = fwd(y[va]) if task_type == "regression" else y[va]
        model.fit(X.iloc[tr], y_tr, None if w_all is None else w_all[tr], X.iloc[va], y_va)
        p = model.predict(X.iloc[va])
        oof[va] = inv(p) if task_type == "regression" else p
        fold_scores.append(M.score(metric, y[va], oof[va]))
        best_iters.append(model.best_iter)
        if not profile["refit_full"]:
            pt = model.predict(X.iloc[n_tr:])
            test_pred += (inv(pt) if task_type == "regression" else pt) / len(folds)
        imps = model.importances(X.columns)

    if profile["refit_full"]:
        X = build(None) if uses_target else X_static
        n_iter = max(20, int(np.mean(best_iters) * 1.15))
        model = Model(spec["model"], spec.get("params"), task_type, n_classes, spec.get("seed", 42))
        y_fit = fwd(y) if task_type == "regression" else y
        model.fit(X.iloc[:n_tr], y_fit, w_all, n_iter=n_iter)
        pt = model.predict(X.iloc[n_tr:])
        test_pred = inv(pt) if task_type == "regression" else pt
        imps = model.importances(X.columns)

    mask = ~np.isnan(oof if oof.ndim == 1 else oof[:, 0])
    total = M.score(metric, y[mask], oof[mask])
    if not np.all(np.isfinite(test_pred)):
        raise ValueError("Предсказания на test содержат NaN/inf")
    np.save(exp_dir / "oof.npy", oof)
    np.save(exp_dir / "test.npy", test_pred)
    dump_json({"status": "ok", "score": total, "fold_scores": fold_scores, "best_iters": best_iters,
               "n_features": int(X.shape[1]), "importances": imps, "seconds": round(time.time() - t0, 1),
               "analysis": error_analysis(profile, train, y, oof, mask)}, exp_dir / "result.json")


if __name__ == "__main__":
    d = Path(sys.argv[1])
    try:
        run(d)
    except Exception as e:
        tb = traceback.format_exc()
        dump_json({"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": tb[-3000:]},
                  d / "result.json")
        print(tb, file=sys.stderr)
        sys.exit(1)
