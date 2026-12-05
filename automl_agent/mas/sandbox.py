"""запуск кода агента в отдельном процессе с таймаутом"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from automl_agent.core.utils import SRC_ROOT


def _tail(text: str, limit: int) -> str:
    return text if len(text) <= limit else "...[обрезано]...\n" + text[-limit:]


def run_code(code: str, work: Path, name: str, timeout: float, task_dir: Path, n_jobs: int,
             out_limit: int = 6000, cv_path: Path | None = None) -> dict:
    """сохранить код, запустить в папке задачи, распарсить вывод"""
    scripts = work / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    path = scripts / f"{name}.py"
    path.write_text(code, encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", os.defpath), "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": str(SRC_ROOT), "PYTHONIOENCODING": "utf-8", "AGENT_TASK_DIR": str(task_dir),
        "AGENT_PRED_DIR": str(work / "preds"), "AGENT_N_JOBS": str(n_jobs),
        "OMP_NUM_THREADS": str(n_jobs), "MPLBACKEND": "Agg",
        "AGENT_F1_POS": os.environ.get("AGENT_F1_POS", "1"),  # положительный класс для F1
    }  # ключ API агентам не даём
    if cv_path is not None and Path(cv_path).exists():
        env["AGENT_CV_FOLDS"] = str(cv_path)  # фолды для kit.cv_folds()
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", str(path)], cwd=str(task_dir), env=env, text=True,
                            encoding="utf-8", errors="replace",  # кривой вывод не должен нас ронять
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=max(5.0, timeout))
        status = "ok" if proc.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        status = "timeout"
    res = {"status": status, "returncode": proc.returncode, "seconds": round(time.time() - t0, 1),
           "stdout": _tail(out or "", out_limit), "stderr": _tail(err or "", out_limit // 2),
           "score": None, "extra": {}, "preds": None, "oof": None, "test_proba": None, "script": str(path)}
    for line in (out or "").splitlines():
        if line.startswith("VALIDATION_SCORE="):
            try:
                d = json.loads(line.split("=", 1)[1])
                res["score"], res["extra"] = float(d.pop("score")), d
            except (ValueError, KeyError, TypeError):
                pass
        elif line.startswith("PREDICTIONS_SAVED="):
            res["preds"] = line.split("=", 1)[1].strip()
        elif line.startswith("OOF_SAVED="):
            res["oof"] = line.split("=", 1)[1].strip()
        elif line.startswith("TEST_PROBA_SAVED="):
            res["test_proba"] = line.split("=", 1)[1].strip()
    if status == "timeout":
        res["stderr"] += f"\n[каркас] Превышен лимит времени {timeout:.0f} с — процесс убит."
    return res


def format_result(res: dict) -> str:
    """короткий итог для LLM"""
    head = (f"status={res['status']} seconds={res['seconds']} self_reported_score={res['score']} "
            f"predictions_saved={'yes' if res['preds'] else 'no'} oof_saved={'yes' if res['oof'] else 'no'}")
    parts = [head]
    if res["stdout"].strip():
        parts.append("STDOUT:\n" + res["stdout"].strip())
    if res["stderr"].strip():
        parts.append("STDERR:\n" + res["stderr"].strip())
    return "\n".join(parts)
