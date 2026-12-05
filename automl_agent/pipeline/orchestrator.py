"""конвейер без LLM: бейзлайн -> приёмы -> разные модели -> ансамбль"""

import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from automl_agent.core import metrics as M
from automl_agent.core import submission
from automl_agent.core.ensemble import finalize
from automl_agent.core.profiler import (
    _read,
    adversarial_validation,
    combine_fe,
    detect_entity,
    detect_task,
    encode_target,
    entity_delta_code,
    entity_delta_cols,
    entity_history_code,
    find_files,
    make_folds,
    past_target_code,
)
from automl_agent.core.utils import SRC_ROOT, dump_json, load_json, log, set_log_file

SAFETY_SEC = 6 * 60  # запас по времени
RESEARCH_SHARE = 0.75  # доля времени на приёмы
MAX_EXP_SEC = 40 * 60
SPEED = {"lgbm": 1.0, "xgb": 1.5, "catboost": 3.0}  # кто сколько примерно учится


class Pipeline:
    def __init__(self, task_path: Path, start_time: float):
        self.task_path = task_path
        self.task_dir = task_path.parent
        self.start = start_time
        self.budget = float(os.environ.get("AGENT_TIME_BUDGET", 3600))
        self.hard_deadline = self.start + self.budget - min(SAFETY_SEC, 0.1 * self.budget)
        self.research_deadline = self.start + self.budget * RESEARCH_SHARE
        self.work = self.task_dir / "pipeline_work"
        self.work.mkdir(exist_ok=True)
        (self.work / "exps").mkdir(exist_ok=True)
        set_log_file(self.work / "log.txt", self.start)
        # в режиме MAS пишем в свой файл
        self.sub_path = Path(os.environ.get("AGENT_SUB_PATH") or self.task_dir / "submission.csv")
        self.exps: list[dict] = []
        self.best: dict | None = None
        self.seen_specs: set[str] = set()

    def left(self, deadline: float | None = None) -> float:
        return (deadline or self.hard_deadline) - time.time()

    def est_seconds(self, model: str) -> float:
        own = [e["seconds"] for e in self.exps if e["status"] == "ok" and e["spec"]["model"] == model]
        if own:
            return float(np.median(own[-3:]))
        base = [e["seconds"] / SPEED[e["spec"]["model"]] for e in self.exps if e["status"] == "ok"]
        return (float(np.median(base)) if base else 120.0) * SPEED.get(model, 2.0)

    def run(self) -> None:
        try:
            self._run()
        except Exception:
            log("КРИТИЧЕСКАЯ ОШИБКА:\n" + traceback.format_exc())
            if self.best is not None:
                self.write_best(note="аварийно после ошибки")
        log(f"Готово. Экспериментов: {len(self.exps)}")

    def _run(self) -> None:
        self.setup()
        self.write_constant()
        # на больших данных учим быстрее
        big = self.train.shape[0] * self.train.shape[1] > 2e7
        self.run_experiment({"model": "lgbm", "params": {"learning_rate": 0.1} if big else {},
                             "hypothesis": "baseline: LightGBM на сырых признаках"})
        if self.best is None:
            self.run_experiment({"model": "lgbm", "params": {"learning_rate": 0.2, "num_leaves": 31, "n_estimators": 400,
                                                             "colsample_bytree": 0.5, "max_bin": 63},
                                 "hypothesis": "baseline fallback: быстрый LightGBM"})
        if self.best is None:
            self.run_experiment({"model": "catboost", "hypothesis": "baseline fallback: CatBoost"})
        if self.best is None:
            log("Ни одна базовая модель не обучилась, остаётся константный сабмит")
            return
        self.run_seeds()
        self.final_phase()

    def setup(self) -> None:
        task_text = self.task_path.read_text(encoding="utf-8")
        files = find_files(self.task_dir)
        log("Файлы:", {k: str(v.relative_to(self.task_dir)) if v else None for k, v in files.items()})
        train, test = _read(files["train"]), _read(files["test"])
        sample = _read(files["sample"]) if files["sample"] else None
        task = detect_task(task_text, train, test, sample)
        train = train[train[task["target"]].notna()].reset_index(drop=True)
        y, classes = encode_target(train[task["target"]], task["task_type"], task["output_cols"], task["output_mode"])
        pos = M.f1_positive(classes, y) if task["metric"] == "f1" else None
        if pos is not None:  # воркеры унаследуют
            os.environ["AGENT_F1_POS"] = str(pos)
            log(f"Бинарный F1: положительный класс «{classes[pos]}» (редкий)")
        folds, cv = make_folds(train, test, task, y)
        self.profile = {**task, "classes": classes, "cv": cv, "refit_full": cv["refit_full"],
                        "greater_is_better": M.greater_is_better(task["metric"])}
        log("Профиль:", json.dumps({k: v for k, v in self.profile.items() if k != "classes"}, ensure_ascii=False,
                                   default=str))
        self.train, self.test, self.y = train, test, y
        self.mask = np.zeros(len(train), bool)
        for _, va in folds:
            self.mask[va] = True
        with open(self.work / "data.pkl", "wb") as f:
            pickle.dump({"train": train, "test": test, "y": y}, f)
        with open(self.work / "folds.pkl", "wb") as f:
            pickle.dump(folds, f)
        dump_json(self.profile, self.work / "profile.json")
        self.analyze_structure()

    def analyze_structure(self) -> None:
        """сдвиг train/test и сущности во времени"""
        p = self.profile
        skip = {p["target"], p["id_col"]}
        self.adv = {"auc": 0.5, "shifted": []}
        self.entity = None
        try:
            self.adv = adversarial_validation(self.train, self.test, skip | {p["cv"].get("time_col")})
            log("Adversarial validation:", self.adv)
        except Exception as e:
            log(f"Adversarial validation не удалась: {type(e).__name__}: {e}")
        if p["cv"]["scheme"] == "time":
            try:
                self.entity = detect_entity(self.train, self.test, p["cv"]["time_col"], skip, self.adv["shifted"])
                if self.entity:
                    self.entity["delta_cols"] = entity_delta_cols(self.train, self.entity["key"], p["cv"]["time_col"],
                                                                  p["target"], skip)
                log("Сущность во времени:", self.entity)
            except Exception as e:
                log(f"Поиск сущностей не удался: {type(e).__name__}: {e}")

    def write_constant(self) -> None:
        """сабмит-константа на всякий случай"""
        n = len(self.test)
        if self.profile["task_type"] == "regression":
            v = np.median(self.y) if self.profile["metric"] in ("mae", "mape") else np.mean(self.y)
            pred = np.full(n, v)
        else:
            prior = np.bincount(self.y, minlength=len(self.profile["classes"])) / len(self.y)
            pred = np.tile(prior, (n, 1))
        submission.write(pred, self.test, self.profile, self.sub_path, "константа")

    def run_experiment(self, spec: dict) -> dict | None:
        prefer_simpler = bool(spec.get("prefer_simpler"))
        spec = {"model": spec.get("model", "lgbm"), "params": spec.get("params") or {},
                "fe_code": spec.get("fe_code") or "", "target_transform": spec.get("target_transform") or "none",
                "class_weight": spec.get("class_weight"), "drop_cols": spec.get("drop_cols") or [],
                "hypothesis": spec.get("hypothesis", ""), "seed": int(spec.get("seed", 42))}
        if spec["model"] not in SPEED:
            spec["model"] = "lgbm"
        key = hashlib.md5(json.dumps({k: v for k, v in spec.items() if k != "hypothesis"}, sort_keys=True,
                                     default=str).encode()).hexdigest()
        if key in self.seen_specs:
            log("Пропуск: такой эксперимент уже был")
            return {"status": "duplicate"}
        self.seen_specs.add(key)
        exp_id = f"e{len(self.exps):03d}"
        d = self.work / "exps" / exp_id
        d.mkdir(parents=True, exist_ok=True)
        dump_json(spec, d / "spec.json")
        timeout = min(MAX_EXP_SEC, self.left() - 30)
        if timeout < 30:
            return None
        log(f"{exp_id} старт [{spec['model']}] {spec['hypothesis'][:150]}")
        t0 = time.time()
        try:
            proc = subprocess.run([sys.executable, "-m", "automl_agent.pipeline.worker", str(d)], cwd=str(SRC_ROOT),
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                  env={**os.environ, "PYTHONPATH": str(SRC_ROOT)})
            if proc.returncode != 0 and not (d / "result.json").exists():
                dump_json({"status": "error", "error": proc.stderr[-2000:]}, d / "result.json")
            res = load_json(d / "result.json")
        except subprocess.TimeoutExpired:
            res = {"status": "error", "error": f"timeout {timeout:.0f}s"}
        res.setdefault("seconds", round(time.time() - t0, 1))
        exp = {"id": exp_id, "spec": spec, **res, "dir": d}
        if res["status"] == "ok":
            exp["kept"] = self.accept(res, prefer_simpler)
            log(f"{exp_id} {self.profile['metric']}={res['score']:.5f} folds={np.round(res['fold_scores'], 4).tolist()} "
                f"{res['seconds']}s {'НОВЫЙ ЛУЧШИЙ' if exp['kept'] else ''}")
        else:
            exp["kept"] = False
            log(f"{exp_id} ошибка: {res.get('error', '')[:300]}")
        self.exps.append(exp)
        if exp["kept"]:
            self.best = exp
            self.write_best(note=f"лучший {exp_id}")
        self.save_journal()
        return exp

    def accept(self, res: dict, prefer_simpler: bool = False) -> bool:
        """берём, если лучше в среднем и почти на всех фолдах"""
        if self.best is None:
            return bool(np.isfinite(res["score"]))
        metric, prev = self.profile["metric"], self.best["score"]
        if prefer_simpler:
            slack = 2e-3 * max(abs(prev), 1e-3)
            worst_ok = prev - slack if M.greater_is_better(metric) else prev + slack
            return M.is_better(res["score"], worst_ok, metric)
        if not M.is_better(res["score"], prev, metric, 3e-4 * max(abs(prev), 1e-3)):
            return False
        a, b = res.get("fold_scores") or [], self.best.get("fold_scores") or []
        if len(a) != len(b) or len(a) < 2:
            return True
        wins = sum(M.is_better(x, y, metric) or x == y for x, y in zip(a, b))
        return wins >= int(np.ceil(0.75 * len(a)))

    def load_preds(self, exp: dict) -> dict:
        return {"id": exp["id"], "score": exp["score"], "oof": np.load(exp["dir"] / "oof.npy"),
                "test": np.load(exp["dir"] / "test.npy")}

    def write_best(self, note: str, ensemble: bool = False) -> None:
        ok = [e for e in self.exps if e["status"] == "ok"]
        if ensemble:
            ok.sort(key=lambda e: e["score"], reverse=self.profile["greater_is_better"])
            pool = [self.load_preds(e) for e in ok[:10]]
        else:
            pool = [self.load_preds(self.best)]
        test_pred, report, raw = finalize(pool, self.y, self.mask, self.profile)
        log(f"Финализация ({note}): {report}")
        dump_json(report, self.work / "final_report.json")
        np.save(self.work / "test_raw.npy", raw)  # пригодится ансамблю в MAS
        submission.write(test_pred, self.test, self.profile, self.sub_path, note)

    def save_journal(self) -> None:
        rows = [{"id": e["id"], "model": e["spec"]["model"], "hypothesis": e["spec"]["hypothesis"],
                 "status": e["status"], "score": e.get("score"), "kept": e["kept"], "seconds": e.get("seconds")}
                for e in self.exps]
        pd.DataFrame(rows).to_csv(self.work / "results.tsv", sep="\t", index=False)

    def seed_specs(self) -> list:
        """проверенные приёмы, применяются поверх текущего лучшего"""
        p = self.profile
        seeds = []
        if self.entity:
            code = entity_history_code(self.entity["key"], p["cv"]["time_col"], p["target"])
            seeds.append(lambda b: None if b["fe_code"] else
                         {**b, "fe_code": code, "hypothesis": f"seed: история сущности {self.entity['key']}"})
            dcols = self.entity.get("delta_cols") or []
            if dcols:
                delta = entity_delta_code(self.entity["key"], p["cv"]["time_col"], p["target"], dcols)
                seeds.append(lambda b: None if "ent_delta__" in (b["fe_code"] or "") else
                             {**b, "fe_code": combine_fe(b["fe_code"] or "", delta),
                              "hypothesis": f"seed: прошлое значение и изменение признаков сущности {dcols}"})
        tcol = p["cv"].get("time_col")
        if p["task_type"] == "regression" and p["cv"]["scheme"] == "time" and tcol:
            # категории с 2–200 значениями: средний таргет за прошлые периоды
            cats = [c for c in self.train.columns if c not in (p["target"], p["id_col"], tcol)
                    and not pd.api.types.is_numeric_dtype(self.train[c]) and 2 <= self.train[c].nunique() <= 200][:6]
            if cats:
                past = past_target_code(cats, tcol, p["target"])
                seeds.append(lambda b: None if "past_te__" in (b["fe_code"] or "") else
                             {**b, "fe_code": combine_fe(b["fe_code"] or "", past),
                              "hypothesis": f"seed: средний таргет категорий за прошлые периоды {cats}"})
        shifted = [c for c in self.adv.get("shifted", []) if c != p["cv"].get("time_col")]
        if shifted and self.adv["auc"] >= 0.7:
            seeds.append(lambda b: {**b, "drop_cols": sorted(set(b["drop_cols"]) | set(shifted)), "prefer_simpler": True,
                                    "hypothesis": f"seed: убрать признаки со сдвигом train/test {shifted[:8]}"})
        if p["task_type"] == "regression" and self.y.min() >= 0:
            seeds.append(lambda b: {**b, "target_transform": "log1p", "hypothesis": "seed: log1p таргета"})
        if p["task_type"] == "classification" and len(p["classes"]) > 2 and M.uses_labels(p["metric"]):
            seeds.append(lambda b: {**b, "class_weight": "sqrt", "hypothesis": "seed: sqrt-веса классов"})
        seeds.append(lambda b: {**b, "params": {**b["params"], "learning_rate": 0.03, "min_child_samples": 50,
                                                "colsample_bytree": 0.5, "reg_lambda": 5.0},
                                "hypothesis": "seed: регуляризованный LGBM"} if b["model"] == "lgbm" else None)
        seeds.append(lambda b: {**b, "params": {**b["params"], "num_leaves": 255, "learning_rate": 0.03,
                                                "min_child_samples": 10},
                                "hypothesis": "seed: более сложный LGBM"} if b["model"] == "lgbm" else None)
        return seeds

    def run_seeds(self) -> None:
        for make in self.seed_specs():
            spec = make(self.best["spec"])
            if spec is None:
                continue
            if self.left(self.research_deadline) < self.est_seconds(spec["model"]):
                log("Проверенные приёмы: время вышло")
                break
            self.run_experiment(spec)

    def final_phase(self) -> None:
        b = self.best["spec"]
        n_cls = len(self.profile["classes"]) if self.profile.get("classes") else 0
        for model in ("catboost", "xgb", "lgbm"):
            if model == b["model"] and model != "lgbm":
                continue
            if model == "catboost" and n_cls > 5 and len(self.train) > 30000:
                # MultiClass CatBoost на больших данных не успевает
                log(f"Пропуск catboost: {n_cls} классов на {len(self.train)} строках не успевает")
                continue
            spec = {**b, "model": model, "params": {} if model != b["model"] else b["params"],
                    "hypothesis": f"diversity: лучшие признаки на {model}"}
            if model == "lgbm" and model == b["model"]:
                spec["params"] = {**b["params"], "colsample_bytree": 0.5, "learning_rate": 0.03}
                spec["hypothesis"] = "diversity: LGBM с другим сэмплированием признаков"
            if self.left() - 120 < self.est_seconds(model) * 1.3:
                log(f"Пропуск {model}: не хватает времени")
                continue
            self.run_experiment(spec)
        for seed in (7, 2024):
            if self.left() - 120 < self.est_seconds(b["model"]) * 1.3:
                break
            self.run_experiment({**b, "seed": seed, "hypothesis": f"bagging: лучший спек, seed={seed}"})
        self.write_best(note="финальный ансамбль", ensemble=True)


if __name__ == "__main__":  # можно запускать отдельно
    _start = time.time()
    Pipeline(Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve(), start_time=_start).run()
