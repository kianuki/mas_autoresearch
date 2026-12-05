import json
import os
import time
from pathlib import Path

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]  # отсюда импортируется automl_agent
SERVICE_DIRS = {"pipeline_work", "mas_work"}  # наши рабочие папки внутри задачи

_LOG_FILE: Path | None = None
_T0 = time.time()


def set_log_file(path: Path, t0: float) -> None:
    global _LOG_FILE, _T0
    _LOG_FILE = path
    _T0 = t0


def log(*parts) -> None:
    msg = f"[{time.time() - _T0:7.1f}s] " + " ".join(str(p) for p in parts)
    print(msg, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def dump_json(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def n_jobs() -> int:
    """сколько потоков давать моделям"""
    cap = int(os.environ.get("AGENT_N_JOBS", "8"))
    return max(1, min(os.cpu_count() or 1, cap))
