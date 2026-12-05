"""любой DataFrame -> матрица для бустингов"""

import re

import numpy as np
import pandas as pd

FE_HEADER = "import numpy as np\nimport pandas as pd\n"
HIGH_CARD = 1000  # много значений -> частота + код, иначе LGBM переобучается
TEXT_SVD_DIM = 16
_TEXT_CACHE: dict = {}


def compile_fe(code: str | None):
    """exec кода add_features от LLM"""
    if not code or not code.strip():
        return None
    ns: dict = {"np": np, "pd": pd}
    exec(compile(FE_HEADER + code, "<fe_code>", "exec"), ns)
    fn = ns.get("add_features")
    if fn is None:
        raise ValueError("В коде нет функции add_features(df)")
    return fn


def _is_datetime_like(s: pd.Series, name: str) -> pd.Series | None:
    sample = s.dropna().astype(str).head(300)
    if sample.empty:
        return None
    if not (re.search(r"date|time|dt|дата", name.lower()) or sample.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean() > 0.9):
        return None
    try:
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return None
    if parsed.notna().sum() < 0.9 * s.notna().sum():
        return None
    return parsed


def base_prepare(df: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    """числа как есть, даты на части, текст в длины/svd, строки в category"""
    df = df.drop(columns=[c for c in drop if c in df.columns])
    out = {}
    for c in df.columns:
        s = df[c]
        name = str(c)
        if pd.api.types.is_bool_dtype(s):
            out[name] = s.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            out[name] = s.replace([np.inf, -np.inf], np.nan)
        elif pd.api.types.is_datetime64_any_dtype(s):
            _expand_dt(out, name, s)
        elif isinstance(s.dtype, pd.CategoricalDtype):
            out[name] = s
        else:
            parsed = _is_datetime_like(s, name)
            if parsed is not None:
                _expand_dt(out, name, parsed)
                continue
            s = s.astype("string")
            words = s.dropna().head(2000).str.split().str.len()
            nun = s.nunique()
            if len(words) and words.mean() >= 4 and nun > 0.3 * s.notna().sum():
                out[name + "__len"] = s.str.len().astype(float)
                out[name + "__words"] = s.str.split().str.len().astype(float)
                out.update(_text_svd(s, name))
            elif nun > HIGH_CARD or (nun > 100 and nun > 0.3 * s.notna().sum()):
                out[name + "__freq"] = s.map(s.value_counts()).astype(float)
                out[name + "__code"] = pd.Series(pd.factorize(s, sort=True)[0], index=s.index).replace(-1, np.nan).astype(float)
            else:
                out[name] = s.astype(object).where(s.notna(), None).astype("category")
    res = pd.DataFrame(out, index=df.index)
    res.columns = [re.sub(r"[^0-9a-zA-Z_а-яА-Я]", "_", c) for c in res.columns]
    res = res.loc[:, ~pd.Index(res.columns).duplicated()]
    return res


def _text_svd(s: pd.Series, name: str) -> dict:
    """tf-idf + svd, кешируем между фолдами"""
    key = (name, len(s), int(pd.util.hash_pandas_object(s, index=False).sum()))
    if key not in _TEXT_CACHE:
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            tf = TfidfVectorizer(max_features=30000, min_df=3, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
            m = tf.fit_transform(s.fillna(""))
            dim = min(TEXT_SVD_DIM, m.shape[1] - 1)
            comp = TruncatedSVD(dim, random_state=0).fit_transform(m) if dim >= 2 else np.zeros((len(s), 0))
            _TEXT_CACHE[key] = {f"{name}__svd{i}": comp[:, i] for i in range(comp.shape[1])}
        except Exception:  # пустой словарь и т.п.
            _TEXT_CACHE[key] = {}
    return {k: pd.Series(v, index=s.index) for k, v in _TEXT_CACHE[key].items()}


def _expand_dt(out: dict, name: str, s: pd.Series) -> None:
    # в UTC без пояса, иначе вычитание ниже падает
    s = pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)
    out[name + "__year"] = s.dt.year.astype(float)
    out[name + "__month"] = s.dt.month.astype(float)
    out[name + "__day"] = s.dt.day.astype(float)
    out[name + "__dow"] = s.dt.dayofweek.astype(float)
    if (s.dt.hour.fillna(0) != 0).any():
        out[name + "__hour"] = s.dt.hour.astype(float)
    out[name + "__ord"] = (s - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0


def cat_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
