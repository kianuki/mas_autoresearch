"""запись сабмита (атомарно, чтобы не остался битый файл)"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.core.utils import log


def build_frame(pred: np.ndarray, test: pd.DataFrame, profile: dict) -> pd.DataFrame:
    id_col, mode, cols = profile["id_col"], profile["output_mode"], profile["output_cols"]
    out = pd.DataFrame({id_col: test[id_col].to_numpy()}) if id_col else pd.DataFrame(index=range(len(test)))
    classes = profile.get("classes")
    if mode == "value":
        out[cols[0]] = np.asarray(pred, dtype=float)
    elif mode == "label":
        out[cols[0]] = [classes[i] for i in np.asarray(pred).argmax(1)]
    elif mode == "proba":
        p = np.asarray(pred, dtype=float)
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        out[cols[0]] = p[:, 1] if p.shape[1] == 2 else p.max(1)
    elif mode == "proba_columns":
        p = np.asarray(pred, dtype=float)
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        for i, c in enumerate(cols):
            out[c] = p[:, i] if i < p.shape[1] else 0.0
    else:
        raise ValueError(mode)
    return out


def validate(df: pd.DataFrame, test: pd.DataFrame, profile: dict) -> None:
    id_col = profile["id_col"]
    assert len(df) == len(test), "число строк не совпадает с test"
    if id_col:
        assert (df[id_col].to_numpy() == test[id_col].to_numpy()).all(), "порядок id не совпадает"
        assert df[id_col].is_unique, "дубли id"
    for c in profile["output_cols"]:
        assert df[c].notna().all(), f"пропуски в {c}"
        if profile["output_mode"] != "label":
            assert np.isfinite(df[c].astype(float)).all(), f"inf в {c}"
    if profile["output_mode"] == "label":
        allowed = set(map(str, profile["classes"]))
        assert set(df[profile["output_cols"][0]].astype(str)) <= allowed, "метки вне списка классов"


def write(pred: np.ndarray, test: pd.DataFrame, profile: dict, path: Path, note: str = "") -> bool:
    try:
        df = build_frame(pred, test, profile)
        validate(df, test, profile)
        tmp = path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
        log(f"submission.csv обновлён ({note})")
        return True
    except Exception as e:
        log(f"НЕ удалось записать сабмит ({note}): {type(e).__name__}: {e}")
        return False
