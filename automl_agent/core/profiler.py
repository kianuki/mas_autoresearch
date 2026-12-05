"""разбор задачи без LLM: файлы, таргет, метрика, валидация"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

from automl_agent.core import metrics as M
from automl_agent.core.utils import SERVICE_DIRS, log

N_FOLDS = 5
BIG_ROWS = 300_000  # на больших данных хватит 3 фолдов


def _find(task_dir: Path, names: list[str], exclude: tuple[str, ...] = ()) -> Path | None:
    for name in names:
        cands = [p for p in task_dir.rglob(name)
                 if p.is_file() and not SERVICE_DIRS & set(p.parts)
                 and not any(e in p.name.lower() for e in exclude)]
        if cands:
            return sorted(cands, key=lambda p: (len(p.parts), str(p)))[0]
    return None


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def find_files(task_dir: Path) -> dict:
    files = {
        "train": _find(task_dir, ["train.csv", "train.parquet", "*train*.csv", "*train*.parquet"]),
        "test": _find(task_dir, ["test.csv", "test.parquet", "*test*.csv", "*test*.parquet"]),
        "sample": _find(task_dir, ["sample_submission.csv", "*sample*.csv", "*submission*.csv"],
                        exclude=("submission.csv.tmp",)),
        "dictionary": _find(task_dir, ["data_dictionary.csv", "*dictionary*.csv", "*description*.csv"]),
    }
    if files["sample"] is not None and files["sample"].name == "submission.csv":
        files["sample"] = None  # это наш же выход
    return files


def detect_task(task_text: str, train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame | None) -> dict:
    # id — общая колонка sample и test
    id_col = None
    if sample is not None:
        common = [c for c in sample.columns if c in test.columns]
        if common:
            id_col = common[0]
    if id_col is None:
        for c in test.columns:
            if c.lower() in ("id", "row_id", "index") or c.lower().endswith("_id") and test[c].is_unique:
                id_col = c
                break

    only_train = [c for c in train.columns if c not in test.columns and c != id_col]
    output_cols = [c for c in sample.columns if c != id_col] if sample is not None else only_train[:1]
    output_mode = "single"
    if len(output_cols) == 1 and output_cols[0] in train.columns:
        target = output_cols[0]
    elif only_train:
        target = only_train[0]
        if len(output_cols) > 1:
            output_mode = "proba_columns"  # колонки сабмита = классы
    else:
        raise RuntimeError("Не удалось определить таргет")

    y = train[target]
    metric = M.detect_metric(task_text)
    text_low = task_text.lower()
    if metric is not None and _contradicts_target(M.METRICS[metric][2], y):
        log(f"Метрика «{metric}» из текста не подходит таргету `{target}` — тип задачи по таргету")
        metric = None
    if metric is not None:
        task_type = M.METRICS[metric][2]
    elif y.dtype == object or str(y.dtype) in ("bool", "category"):
        task_type = "classification"
    elif y.nunique() <= 2:
        task_type = "classification"
    elif (np.allclose(y.dropna(), y.dropna().round()) and y.nunique() <= 30
          and re.search(r"класс|classif", text_low)):
        task_type = "classification"
    else:
        task_type = "regression"
    if metric is None:
        metric = "rmse" if task_type == "regression" else ("roc_auc" if y.nunique() == 2 else "f1_macro")
        log(f"Метрика не найдена в описании, по умолчанию: {metric}")

    if task_type == "classification" and output_mode == "single":
        output_mode = "label" if M.uses_labels(metric) else "proba"
        if metric in ("roc_auc", "pr_auc", "logloss") and y.nunique() > 2 and sample is not None:
            output_mode = "label" if len(output_cols) == 1 else "proba_columns"
    if task_type == "regression":
        output_mode = "value"

    return {"id_col": id_col, "target": target, "task_type": task_type, "metric": metric,
            "output_mode": output_mode, "output_cols": output_cols}


def _contradicts_target(task_type: str, y: pd.Series) -> bool:
    """метрика из текста не сходится с таргетом"""
    s = y.dropna()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if task_type == "regression":
        return not numeric
    return numeric and s.nunique() > 50 and not np.allclose(s, s.round())


def _looks_iso_date(s: pd.Series) -> bool:
    """похоже на даты вида 2024-01-31"""
    sample = s.dropna().astype(str).head(300)
    return len(sample) > 0 and float(sample.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean()) > 0.9


def encode_target(y: pd.Series, task_type: str, output_cols: list[str], output_mode: str):
    if task_type == "regression":
        return y.astype(float).to_numpy(), None
    classes = sorted(y.dropna().unique().tolist(), key=lambda v: (str(type(v)), v))
    if output_mode == "proba_columns":
        str_cls = {str(c): c for c in classes}
        if all(c in str_cls for c in output_cols):
            classes = [str_cls[c] for c in output_cols]
    mapping = {c: i for i, c in enumerate(classes)}
    return y.map(mapping).to_numpy().astype(int), classes


def _detect_time_col(train: pd.DataFrame, test: pd.DataFrame, skip: set) -> str | None:
    """колонка, по которой test целиком позже train"""
    best = None
    for c in train.columns:
        if c in skip or c not in test.columns:
            continue
        s_tr, s_te = train[c], test[c]
        if s_tr.dtype == object:
            if not (re.search(r"date|time|dt|day|month|year|дата|период", c.lower()) or _looks_iso_date(s_tr)):
                continue
            # без utc смешанные пояса остаются строками
            s_tr = pd.to_datetime(s_tr, errors="coerce", utc=True)
            s_te = pd.to_datetime(s_te, errors="coerce", utc=True)
            if s_tr.notna().mean() < 0.9:
                continue
        if not (pd.api.types.is_numeric_dtype(s_tr) or pd.api.types.is_datetime64_any_dtype(s_tr)):
            continue
        if s_tr.notna().mean() < 0.95 or s_te.notna().mean() < 0.95:
            continue
        if s_te.min() > s_tr.max():
            nun = s_tr.nunique()
            if nun > 1 and (best is None or nun > best[1]):
                best = (c, nun)
    return best[0] if best else None


def time_folds(t: pd.Series) -> list:
    """expanding window, 2 фолда"""
    if t.dtype == object:
        t = pd.to_datetime(t, errors="coerce")
    n = len(t)
    uniq = np.sort(t.dropna().unique())
    folds = []
    if len(uniq) <= 30:
        for v in uniq[-2:]:
            tr = np.where(t < v)[0]
            va = np.where(t == v)[0]
            if len(tr) > 0.2 * n and len(va) > 0:
                folds.append((tr, va))
    else:
        for q0, q1 in ((0.8, 0.9), (0.9, 1.01)):
            lo, hi = t.quantile(q0), t.quantile(min(q1, 1.0))
            tr = np.where(t <= lo)[0]
            va = np.where((t > lo) & ((t <= hi) if q1 <= 1 else True))[0]
            if len(tr) > 0.2 * n and len(va) > 0:
                folds.append((tr, va))
    return folds


def make_folds(train: pd.DataFrame, test: pd.DataFrame, task: dict, y: np.ndarray) -> tuple[list, dict]:
    n = len(train)
    skip = {task["id_col"], task["target"]}
    time_col = _detect_time_col(train, test, skip)
    if time_col is not None:
        folds = time_folds(train[time_col])
        if folds:
            info = {"scheme": "time", "time_col": time_col, "refit_full": True,
                    "description": f"временной сплит по `{time_col}` (test целиком позже train): "
                                   f"{len(folds)} фолда expanding window, валидация на последних периодах, "
                                   f"финальная модель переобучается на всём train"}
            return folds, info

    feats = [c for c in train.columns if c not in skip]
    info = {"scheme": "kfold", "refit_full": False}
    n_folds = 3 if n > BIG_ROWS else N_FOLDS
    if task["task_type"] == "classification":
        h_tr = pd.util.hash_pandas_object(train[feats], index=False).to_numpy()
        h_te = pd.util.hash_pandas_object(test[[c for c in feats if c in test.columns]], index=False).to_numpy()
        dup_rate = float(pd.Series(h_tr).duplicated(keep=False).mean())
        test_overlap = float(np.isin(h_te, h_tr).mean())
        info.update(dup_rate=round(dup_rate, 4), test_overlap=round(test_overlap, 4))
        min_count = np.bincount(y).min()
        n_splits = int(min(n_folds, max(2, min_count)))
        if dup_rate > 0.05 and test_overlap < 0.5 * dup_rate:
            folds = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=42).split(train, y, h_tr))
            info["scheme"] = "group_kfold"
            info["description"] = (f"StratifiedGroupKFold({n_splits}) по хешу признаков: {dup_rate:.1%} строк train "
                                   f"— дубликаты, а в test их пересечение с train лишь {test_overlap:.1%}")
        else:
            folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=42).split(train, y))
            info["description"] = (f"StratifiedKFold({n_splits}); дубликаты в train {dup_rate:.1%}, "
                                   f"пересечение test с train {test_overlap:.1%}")
    else:
        # дубли не должны попасть и в train, и в valid
        h_tr = pd.util.hash_pandas_object(train[feats], index=False).to_numpy()
        h_te = pd.util.hash_pandas_object(test[[c for c in feats if c in test.columns]], index=False).to_numpy()
        dup_rate = float(pd.Series(h_tr).duplicated(keep=False).mean())
        test_overlap = float(np.isin(h_te, h_tr).mean()) if len(h_te) else 0.0
        info.update(dup_rate=round(dup_rate, 4), test_overlap=round(test_overlap, 4))
        if dup_rate > 0.05 and test_overlap < 0.5 * dup_rate:
            from sklearn.model_selection import GroupKFold
            folds = list(GroupKFold(n_folds).split(train, y, h_tr))
            info["scheme"] = "group_kfold"
            info["description"] = (f"GroupKFold({n_folds}) по хешу признаков: {dup_rate:.1%} строк train — дубликаты, "
                                   f"а в test их пересечение с train лишь {test_overlap:.1%}")
        else:
            folds = list(KFold(n_folds, shuffle=True, random_state=42).split(train))
            info["description"] = f"KFold({n_folds})"
    return folds, info


def adversarial_validation(train: pd.DataFrame, test: pd.DataFrame, skip: set, max_rows: int = 20000,
                           max_rounds: int = 8) -> dict:
    """train vs test: насколько разные и какие фичи выдают сдвиг"""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    from automl_agent.core.preprocessing import base_prepare
    from automl_agent.core.utils import n_jobs

    cols = [c for c in train.columns if c not in skip and c in test.columns]
    if not cols:
        return {"auc": 0.5, "shifted": []}
    tr = train[cols].sample(min(len(train), max_rows), random_state=0)
    te = test[cols].sample(min(len(test), max_rows), random_state=0)
    X = base_prepare(pd.concat([tr, te], ignore_index=True), [])
    y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
    # base_prepare мог переименовать колонки
    back = {re.sub(r"[^0-9a-zA-Z_а-яА-Я]", "_", str(c)): c for c in cols}
    shifted, first_auc, auc, top = [], None, 0.5, {}
    for _ in range(max_rounds):
        clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, n_jobs=n_jobs(), verbose=-1)
        p = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, p))
        if first_auc is None:
            first_auc = auc
            clf.fit(X, y)
            imp = pd.Series(clf.booster_.feature_importance("gain"), index=X.columns)
            top = (imp / max(imp.sum(), 1e-12)).sort_values(ascending=False).head(8).round(3).to_dict()
        if auc < 0.7 or len(shifted) >= 0.5 * len(cols) or X.shape[1] <= 1:
            break
        clf.fit(X, y)
        imp = pd.Series(clf.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
        share = imp / max(imp.sum(), 1e-12)
        # выкидываем всё с долей >= 10%
        drop = list(share[share >= 0.1].index) or [share.index[0]]
        X = X.drop(columns=drop)
        for d in drop:
            src = back.get(d.split("__")[0], d)
            if src not in shifted:
                shifted.append(src)
    return {"auc": round(first_auc or 0.5, 4), "auc_after": round(auc, 4), "shifted": shifted, "top": top}


def detect_entity(train: pd.DataFrame, test: pd.DataFrame, time_col: str, skip: set, exclude: list) -> dict | None:
    """ищем ключ сущности, которая повторяется во времени (здание, клиент...)"""
    cols = [c for c in train.columns if c not in skip and c != time_col and c not in exclude and c in test.columns]
    if not cols:
        return None
    both = pd.concat([train[cols + [time_col]], test[cols + [time_col]]], ignore_index=True)
    t = both[time_col]
    if t.nunique() > 30:  # мелкое время режем на ~10 периодов
        if not pd.api.types.is_numeric_dtype(t):
            t = (pd.to_datetime(t, errors="coerce", utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
        t = pd.qcut(t.rank(method="first"), 10, labels=False)
    t = t.astype(str).to_numpy()
    n_tr = len(train)

    def stats(key_cols):
        h = pd.util.hash_pandas_object(both[key_cols], index=False).to_numpy()
        per_period = pd.Series(1, index=pd.MultiIndex.from_arrays([h, t])).groupby(level=[0, 1]).size().mean()
        repeat = float(np.isin(h[n_tr:], h[:n_tr]).mean())
        return repeat, float(per_period)

    key, rep, within = [], 1.0, float("inf")
    while len(key) < 8:
        cands = []
        for c in cols:
            if c in key:
                continue
            r2, w2 = stats(key + [c])
            if r2 >= max(0.1, 0.5 * rep):
                cands.append((w2, -r2, c))
        if not cands:
            break
        w2, r2, c = min(cands)
        if w2 > within * 0.98:
            break
        key.append(c)
        rep, within = -r2, w2
        if within <= 1.02:
            break
    if not key or rep < 0.1 or within > 1.3:
        return None
    n_keys = pd.util.hash_pandas_object(both[key], index=False).nunique()
    if len(both) / n_keys < 1.5:  # сущности должны повторяться
        return None
    return {"key": key, "test_repeat": round(rep, 4), "rows_per_period": round(within, 3)}


def entity_history_code(key: list, time_col: str, target: str) -> str:
    """фичи: прошлые таргеты той же сущности"""
    return f'''def add_features(df):
    key_cols = {key!r}
    tcol, target = {time_col!r}, {target!r}
    key = pd.util.hash_pandas_object(df[key_cols], index=False).to_numpy()
    t = df[tcol]
    if not pd.api.types.is_numeric_dtype(t):
        t = (pd.to_datetime(t, errors="coerce", utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400.0
    t = t.astype(float)
    t = t.fillna(t.min() - 1 if t.notna().any() else 0.0)
    d = pd.DataFrame({{"k": key, "t": t.to_numpy(), "row": np.arange(len(df))}})
    known = df[target].notna().to_numpy()
    agg = (d[known].assign(v=df[target].to_numpy()[known])
           .groupby(["k", "t"], as_index=False).v.mean().sort_values(["k", "t"]))
    g = agg.groupby("k").v
    agg["hist_mean"] = g.transform(lambda s: s.expanding().mean())
    agg["hist_std"] = g.transform(lambda s: s.expanding().std())
    agg["hist_cnt"] = agg.groupby("k").cumcount() + 1
    agg["prev_t"] = agg["t"]
    m = pd.merge_asof(d.sort_values("t"), agg.sort_values("t"), on="t", by="k",
                      allow_exact_matches=False, direction="backward").sort_values("row")
    df["ent_prev_target"] = m["v"].to_numpy()
    df["ent_hist_mean"] = m["hist_mean"].to_numpy()
    df["ent_hist_std"] = m["hist_std"].to_numpy()
    df["ent_hist_cnt"] = m["hist_cnt"].fillna(0).to_numpy()
    df["ent_prev_gap"] = d["t"].to_numpy() - m["prev_t"].to_numpy()
    df["ent_rows"] = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
    return df
'''


def past_target_code(cols: list, time_col: str, target: str) -> str:
    """фичи: средний таргет категории за прошлые периоды"""
    return f'''def add_features(df):
    tcol, target = {time_col!r}, {target!r}
    y = pd.to_numeric(df[target], errors="coerce")
    known = y.notna()
    if not known.any():
        return df
    t = df[tcol]
    if not pd.api.types.is_numeric_dtype(t):
        t = (pd.to_datetime(t, errors="coerce", utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400.0
    t = t.astype(float)
    t = t.fillna(t.min() - 1 if t.notna().any() else 0.0)
    gm = float(y[known].mean())
    for c in [c for c in {cols!r} if c in df.columns]:
        key = df[c].astype(str)
        g = pd.DataFrame({{"k": key[known], "t": t[known], "y": y[known]}})
        agg = g.groupby(["k", "t"]).y.agg(["sum", "count"]).reset_index().sort_values(["k", "t"])
        agg[["cs", "cc"]] = agg.groupby("k")[["sum", "count"]].cumsum()
        rows = pd.DataFrame({{"k": key, "t": t, "row": np.arange(len(df))}}).sort_values("t")
        m = pd.merge_asof(rows, agg.sort_values("t")[["k", "t", "cs", "cc"]], on="t", by="k",
                          allow_exact_matches=False, direction="backward").sort_values("row")
        cs, cc = m["cs"].fillna(0.0).to_numpy(), m["cc"].fillna(0.0).to_numpy()
        df["past_te__" + str(c)] = (cs + 5.0 * gm) / (cc + 5.0)
        df["past_te__" + str(c) + "__n"] = cc
    return df
'''


def combine_fe(*codes: str) -> str:
    """склеить несколько add_features в одну"""
    import hashlib
    blocks = [c.strip() for c in codes if c and c.strip()]
    if len(blocks) <= 1:
        return blocks[0] if blocks else ""
    parts, names = [], []
    for code in blocks:
        name = "_fe_" + hashlib.md5(code.encode("utf-8")).hexdigest()[:12]
        parts.append(code.replace("def add_features(", f"def {name}(", 1))
        names.append(name)
    chain = "\n    ".join(f"df = {n}(df)" for n in names)
    return "\n\n".join(parts) + f"\n\n\ndef add_features(df):\n    {chain}\n    return df\n"


def entity_delta_cols(train: pd.DataFrame, key: list, time_col: str, target: str, skip: set,
                      min_corr: float = 0.2, max_cols: int = 5) -> list:
    """фичи, изменение которых коррелирует с изменением таргета"""
    y = pd.to_numeric(train[target], errors="coerce")
    if not pd.api.types.is_numeric_dtype(y) or y.notna().sum() < 100:
        return []
    k = pd.util.hash_pandas_object(train[key], index=False).to_numpy()
    order = np.lexsort((train[time_col].to_numpy(), k))
    d = train.iloc[order]
    same = np.r_[False, k[order][1:] == k[order][:-1]]
    dy = np.r_[np.nan, np.diff(y.to_numpy()[order])]
    out = []
    for c in d.columns:
        if c in skip or c in key or c == time_col or not pd.api.types.is_numeric_dtype(d[c]):
            continue
        dx = np.r_[np.nan, np.diff(d[c].to_numpy(dtype=float))]
        ok = same & np.isfinite(dx) & np.isfinite(dy)
        if ok.sum() < 200 or np.std(dx[ok]) == 0:
            continue
        r = float(np.corrcoef(dx[ok], dy[ok])[0, 1])
        if abs(r) >= min_corr:
            out.append((abs(r), c))
    return [c for _, c in sorted(out, reverse=True)[:max_cols]]


def entity_delta_code(key: list, time_col: str, target: str, cols: list) -> str:
    """фичи: прошлое значение cols у сущности и дельта"""
    return f'''def add_features(df):
    key_cols, tcol, target, cols = {key!r}, {time_col!r}, {target!r}, {cols!r}
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df
    key = pd.util.hash_pandas_object(df[key_cols], index=False).to_numpy()
    t = df[tcol]
    if not pd.api.types.is_numeric_dtype(t):
        t = (pd.to_datetime(t, errors="coerce", utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400.0
    t = t.astype(float)
    t = t.fillna(t.min() - 1 if t.notna().any() else 0.0)
    d = pd.DataFrame({{"k": key, "t": t.to_numpy(), "row": np.arange(len(df))}})
    known = df[target].notna().to_numpy()
    prev = d[known].assign(**{{"p_" + str(c): pd.to_numeric(df[c], errors="coerce").to_numpy()[known] for c in cols}})
    prev = prev.groupby(["k", "t"], as_index=False).mean(numeric_only=True).sort_values("t")
    m = pd.merge_asof(d.sort_values("t"), prev.drop(columns=["row"]), on="t", by="k",
                      allow_exact_matches=False, direction="backward").sort_values("row")
    for c in cols:
        cur = pd.to_numeric(df[c], errors="coerce").to_numpy()
        df["ent_prev__" + str(c)] = m["p_" + str(c)].to_numpy()
        df["ent_delta__" + str(c)] = cur - m["p_" + str(c)].to_numpy()
    return df
'''
