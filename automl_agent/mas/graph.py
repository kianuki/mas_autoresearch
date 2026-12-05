"""мультиагентка: аналитик -> [исследователь -> инженер -> ревьюер]* -> финал, конвейер в фоне как страховка"""

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from automl_agent import kit
from automl_agent.core import metrics as M
from automl_agent.core.utils import SERVICE_DIRS, SRC_ROOT, dump_json, log, set_log_file
from automl_agent.mas import codegen
from automl_agent.mas import prompts as R
from automl_agent.mas.sandbox import format_result, run_code

SAFETY_SEC = 6 * 60
TOTAL_JOBS = max(1, min(os.cpu_count() or 4, 8))
BASELINE_JOBS = 3
MAX_REVIEW_FIXES = int(os.environ.get("AGENT_REVIEW_FIXES", "2"))  # сколько раз чиним после ревью
N_WORKERS = int(os.environ.get("AGENT_WORKERS", "2"))  # параллельные ветки
MIN_DRAFTS = int(os.environ.get("AGENT_MIN_DRAFTS", "3"))  # сначала пара разных черновиков (как в AIDE)
MAX_DEBUG_DEPTH = 2  # максимум 2 починки подряд

RUN_PYTHON = {"type": "function", "function": {
    "name": "run_python", "description": "Run a short Python snippet in the task folder (fresh process, 120 s limit) "
                                         "and return stdout/stderr. Use it to explore the data.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
SUBMIT_BRIEF = {"type": "function", "function": {
    "name": "submit_brief", "description": "Submit the task brief for the team.",
    "parameters": {"type": "object", "properties": {
        "data_files": {"type": "string", "description": "files, how to load them, keys and joins/aggregations"},
        "train_table": {"type": "string", "description": "file with one labeled row per training object (OOF rows)"},
        "test_table": {"type": "string", "description": "file with the rows to predict"},
        "target": {"type": "string", "description": "exact target column name in train_table (several targets: "
                                                    "comma-separated, in submission order)"},
        "id_col": {"type": "string", "description": "exact id column name (as in the sample submission)"},
        "time_col": {"type": "string", "description": "exact time/period column if test is later in time, else empty"},
        "group_col": {"type": "string", "description": "exact entity/group column that must not be split, else empty"},
        "validation_scheme": {"type": "string", "enum": ["auto", "time", "group", "stratified", "kfold"]},
        "task_type": {"type": "string", "enum": ["regression", "binary", "multiclass", "multilabel", "ranking", "other"]},
        "metric": {"type": "string", "description": "one of " + ", ".join(kit.METRICS) + " or 'custom' "
                                                    "(then call define_metric first)"},
        "metric_note": {"type": "string", "description": "exact metric definition if custom or unusual"},
        "greater_is_better": {"type": "boolean"},
        "submission_format": {"type": "string", "description": "columns, value types (labels/probabilities), row order"},
        "validation": {"type": "string", "description": "validation scheme that mimics train->test and why"},
        "insights": {"type": "string", "description": "key facts about the data, shift, quality problems"},
        "ideas": {"type": "string", "description": "most promising approaches, in priority order"}},
        "required": ["data_files", "train_table", "test_table", "target", "task_type", "metric", "greater_is_better",
                     "submission_format", "validation", "validation_scheme"]}}}
DEFINE_METRIC = {"type": "function", "function": {
    "name": "define_metric",
    "description": "Define the task's evaluation metric when it is not in the registry or has a special form. "
                   "The harness validates it on the real labels and then scores every solution with it.",
    "parameters": {"type": "object", "properties": {
        "code": {"type": "string", "description": "Python code defining `def metric(y_true, y_pred) -> float` on numpy "
                                                  "arrays (y_true: (n,) or (n, T) for several targets; y_pred: what "
                                                  "solutions predict — values, labels or probabilities)"},
        "greater_is_better": {"type": "boolean"},
        "target": {"type": "string", "description": "exact target column(s) in the train table, comma-separated"},
        "description": {"type": "string", "description": "the metric as written in the task"}},
        "required": ["code", "greater_is_better", "description"]}}}
PROPOSE_PLAN = {"type": "function", "function": {
    "name": "propose_plan", "description": "Choose the next experiment.",
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["draft", "improve", "debug"]},
        "parent": {"type": "string", "description": "node id for improve/debug, empty for draft"},
        "idea": {"type": "string", "description": "the hypothesis and why it should help"},
        "steps": {"type": "string", "description": "concrete implementation steps for the engineer"}},
        "required": ["action", "idea", "steps"]}}}
RUN_SOLUTION = {"type": "function", "function": {
    "name": "run_solution", "description": "Run the COMPLETE solution script and get its output, validation score "
                                           "and whether predictions were saved.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
REVIEW = {"type": "function", "function": {
    "name": "review", "description": "Verdict on the experiment.",
    "parameters": {"type": "object", "properties": {
        "approve": {"type": "boolean"}, "issues": {"type": "string"},
        "lesson": {"type": "string", "description": "one sentence for team memory: what changed, what it teaches"}},
        "required": ["approve", "issues", "lesson"]}}}


class State(TypedDict, total=False):
    plan: dict
    node_id: str
    worker: int  # номер ветки
    fix_of: str | None  # какой узел сейчас чиним после ревью
    review_round: int  # сколько уже было починок


class MAS:
    def __init__(self, task_path: Path, start_time: float):
        self.task_path = task_path
        self.task_dir = task_path.parent
        # kit ищет файлы от папки задачи
        os.environ["AGENT_TASK_DIR"] = str(self.task_dir)
        kit.TASK_DIR = self.task_dir
        self.start = start_time
        self.budget = float(os.environ.get("AGENT_TIME_BUDGET", 9000))
        self.deadline = self.start + self.budget - min(SAFETY_SEC, 0.1 * self.budget)
        self.fast = os.environ.get("AGENT_MODE") == "fast"
        self.work = self.task_dir / "mas_work"
        (self.work / "preds").mkdir(parents=True, exist_ok=True)
        set_log_file(self.work / "log.txt", self.start)
        self.sub_path = self.task_dir / "submission.csv"
        self.nodes: list[dict] = []
        self.best: dict | None = None
        self.brief: dict = {}
        self.think_off_ok = True  # если сервер не примет reasoning=false, выключим
        self.cv: dict | None = None  # общие фолды для всех решений
        self.cv_path = self.work / "cv_folds.pkl"  # их же отдаём агентам
        self.metric_fn = None  # кастомная метрика из define_metric
        self.tokens = 0
        self.token_budget = int(os.environ.get("AGENT_LLM_TOKEN_BUDGET", "4000000"))
        self.baseline_proc = None
        self.lock = threading.RLock()  # общий лок для веток
        self.n_workers = 1 if self.fast else max(1, N_WORKERS)
        self.in_progress: dict[int, dict] = {}  # кто чем сейчас занят
        self.node_seq = 0
        self.iterations = 0
        self.eng_base: dict[str, list] = {}  # контекст инженера, нужен для починки после ревью
        self.code_runs: dict[str, str] = {}  # один и тот же скрипт дважды не гоняем
        self.ens_key = None  # состав прошлого ансамбля
        self.baseline_registered = False
        self.sub_bytes: bytes | None = None  # что мы сами записали в сабмит
        # off — без рассуждений
        self.reasoning = {"enabled": False} if os.environ.get("AGENT_LLM_REASONING") == "off" else None

    def left(self) -> float:
        return self.deadline - time.time()

    def n_jobs(self) -> int:
        busy = self.baseline_proc is not None and self.baseline_proc.poll() is None
        return max(1, (TOTAL_JOBS - (BASELINE_JOBS if busy else 0)) // self.n_workers)

    def trace(self, role: str, messages: list, ai, seconds: float) -> None:
        """лог всех вызовов LLM в llm_calls.jsonl"""
        rec = {"t": round(time.time() - self.start, 1), "role": role, "seconds": round(seconds, 1),
               "usage": ai.usage_metadata if ai is not None else None,
               "sent": [{"type": m.type, "content": str(m.content),
                         **({"tool_calls": m.tool_calls} if getattr(m, "tool_calls", None) else {})} for m in messages],
               "reply": None if ai is None else {"content": str(ai.content), "tool_calls": ai.tool_calls,
                                                  "reasoning": (ai.additional_kwargs or {}).get("reasoning_content")}}
        with self.lock, open(self.work / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def llm(self, messages: list, tools: list, max_tokens: int = 12000, temperature: float = 0.4, role: str = "",
            timeout: float = 240, think: bool = True):
        """вызов LLM: ретраи, таймаут, учёт токенов"""
        from langchain_openai import ChatOpenAI
        if self.tokens > self.token_budget:
            log("LLM: бюджет токенов исчерпан")
            return None
        for attempt in range(3):
            remaining = self.left()
            if remaining < 90:
                return None
            try:
                chat = ChatOpenAI(model=os.environ["OPENAI_MODEL"], temperature=temperature,
                                  max_tokens=max_tokens, timeout=min(timeout, remaining - 60), max_retries=0,
                                  extra_body=({"reasoning": self.reasoning} if self.reasoning else
                                              None if think or not self.think_off_ok
                                              else {"reasoning": {"enabled": False}}))
                t0 = time.time()
                ai = chat.bind_tools(tools).invoke(messages)
                usage = ai.usage_metadata or {}
                with self.lock:
                    self.tokens += usage.get("total_tokens", 0)
                log(f"LLM {role} {time.time() - t0:.0f}s, вывод {usage.get('output_tokens')} ток., всего {self.tokens}")
                self.trace(role, messages, ai, time.time() - t0)
                return ai
            except Exception as e:
                code = getattr(e, "status_code", None)
                log(f"LLM ошибка (попытка {attempt + 1}): {type(e).__name__}: {str(e)[:200]}")
                if not think and self.think_off_ok and self.reasoning is None and code in (400, 422):
                    self.think_off_ok = False
                    log("Сервер не принял отключение рассуждений — дальше без этого параметра")
                    continue
                if self.reasoning is not None and code in (400, 422):
                    self.reasoning = None
                    log("Сервер не принял reasoning — дальше без него")
                    continue
                time.sleep(5 * (attempt + 1))
        return None

    def start_baseline(self) -> None:
        """запускаем конвейер в фоне"""
        env = {**os.environ, "AGENT_N_JOBS": str(BASELINE_JOBS),
               "AGENT_TIME_BUDGET": str(int(min(5400, 0.6 * self.budget))),  # ядер мало, дадим побольше времени
               "AGENT_SUB_PATH": str(self.work / "preds" / "baseline.csv")}
        env.pop("AGENT_MODE", None)
        env["PYTHONPATH"] = str(SRC_ROOT)
        self.baseline_proc = subprocess.Popen(
            [sys.executable, "-m", "automl_agent.pipeline.orchestrator", str(self.task_path)], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        log("Страховочный конвейер запущен в фоне")

    def check_baseline(self) -> None:
        with self.lock:
            self._check_baseline()

    def _check_baseline(self) -> None:
        path = self.work / "preds" / "baseline.csv"
        if self.best is None and path.exists():
            self.write_submission(path, "страховка (конвейер)")
        if self.baseline_registered or self.baseline_proc is None or self.baseline_proc.poll() is None:
            return
        self.baseline_registered = True
        report = self.task_dir / "pipeline_work" / "final_report.json"
        profile = self.task_dir / "pipeline_work" / "profile.json"
        node = {"id": "baseline", "action": "tool", "parent": None, "status": "error", "score": None,
                "idea": "deterministic AutoML pipeline (LightGBM/CatBoost/XGB, entity history, ensemble) — its own CV",
                "approved": True, "preds": str(path) if path.exists() else None}
        try:
            rep, prof = json.loads(report.read_text()), json.loads(profile.read_text())
            node["status"] = "ok"
            if prof.get("metric") == self.brief.get("metric"):
                node["score"] = rep.get("postprocessed_oof", rep.get("ensemble_oof"))
            exps = self.task_dir / "pipeline_work" / "exps"
            oof = sum(w * np.load(exps / eid / "oof.npy") for eid, w in rep["weights"].items())
            node["cmp"] = self.harness_score(oof)
            if node["cmp"] is not None:  # OOF конвейера пригодятся для ансамбля
                node["oof_path"] = str(self.work / "preds" / "baseline_oof.npy")
                np.save(node["oof_path"], oof)
                raw = self.task_dir / "pipeline_work" / "test_raw.npy"
                if raw.exists() and node.get("preds") and np.load(raw).ndim == 2:
                    node["test_proba"] = self.align_test_proba(np.load(raw), pd.read_csv(node["preds"]).iloc[:, 0])
            node["idea"] += f"; metric {prof.get('metric')}, CV: {prof.get('cv', {}).get('description')}"
        except Exception:
            pass
        self.nodes.append(node)
        node["lesson"] = f"baseline pipeline (boosting ensemble + seed tricks): harness score {node.get('cmp')}"
        log(f"Страховочный конвейер завершён: своя CV={node['score']}, оценка каркаса={node.get('cmp')}")
        self.consider(node)

    def write_submission(self, preds: str | Path, note: str) -> bool:
        try:
            df = pd.read_csv(preds)
            sample = kit.sample_submission()
            if sample is not None:
                assert list(df.columns) == list(sample.columns) and len(df) == len(sample), "формат не как в sample"
            assert not df.isna().any().any(), "пропуски"
            tmp = self.sub_path.with_suffix(".csv.tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, self.sub_path)
            self.sub_bytes = self.sub_path.read_bytes()  # запоминаем, чтобы агенты не перезаписали
            log(f"submission.csv обновлён: {note}")
            return True
        except Exception as e:
            log(f"Сабмит не записан ({note}): {e}")
            return False

    def guard_submission(self) -> None:
        """агент мог перезаписать submission.csv — возвращаем наш"""
        with self.lock:
            if self.sub_bytes is None:
                return
            try:
                if self.sub_path.exists() and self.sub_path.read_bytes() == self.sub_bytes:
                    return
                tmp = self.sub_path.with_suffix(".csv.tmp")
                tmp.write_bytes(self.sub_bytes)
                os.replace(tmp, self.sub_path)
                log("submission.csv был изменён скриптом агента — восстановлен ответ каркаса")
            except OSError as e:
                log(f"Не удалось проверить submission.csv: {e}")

    def better(self, a: float, b: float) -> bool:
        """направление метрики берём из реестра, а не со слов LLM"""
        metric = self.brief.get("metric")
        if metric in kit.METRICS:
            gib = kit.greater_is_better(metric)
        elif metric == "custom" and self.metric_fn is not None:
            gib = self.metric_meta["greater_is_better"]
        else:
            gib = self.brief.get("greater_is_better")
            gib = True if gib is None else bool(gib)
        return a > b if gib else a < b

    @staticmethod
    def value(node: dict):
        """скор каркаса, если есть, иначе самооценка"""
        return node.get("cmp") if node.get("cmp") is not None else node.get("score")

    def consider(self, node: dict) -> None:
        with self.lock:
            self._consider(node)

    def _consider(self, node: dict) -> None:
        if node["status"] != "ok" or not node.get("approved") or self.value(node) is None or not node.get("preds"):
            return
        if self.best is not None and self.best.get("cmp") is not None and node.get("cmp") is None:
            log(f"{node['id']} нельзя сравнить с {self.best['id']}: нет OOF на общих фолдах")
            return
        if self.best is None or self.better(self.value(node), self.value(self.best)):
            preds = self.postprocessed_labels(node) or node["preds"]
            if self.write_submission(preds, f"лучший {node['id']} оценка={self.value(node):.5f}"):
                self.best = node  # лучший = то, что реально лежит в сабмите

    def class_scales(self, oof: np.ndarray) -> np.ndarray:
        """множители классов по OOF"""
        from automl_agent.core.ensemble import honest_scales
        rows = self.cv["mask"] & ~np.isnan(oof).any(1)
        return honest_scales(oof[rows], np.searchsorted(self.cv["classes"], self.cv["y"][rows]), self.cv["metric"])

    def postprocessed_labels(self, node: dict) -> str | None:
        """метки одиночного решения с множителями классов"""
        cv = self.cv
        if cv is None or not cv["clf"] or cv["metric"] not in kit.METRICS or not M.uses_labels(cv["metric"]) \
                or not node.get("oof_path") or not node.get("test_proba"):
            return None
        try:
            oof = np.load(node["oof_path"], allow_pickle=True).astype(float)
            tp = np.load(node["test_proba"])
            sample = kit.sample_submission()
            if oof.ndim != 2 or oof.shape[1] != len(cv["classes"]) or sample is None or len(sample.columns) != 2 \
                    or tp.shape != (len(sample), oof.shape[1]):
                return None
            out = sample.copy()
            out[sample.columns[1]] = cv["classes"][(tp * self.class_scales(oof)).argmax(1)]
            path = self.work / "preds" / f"{node['id']}_pp.csv"
            out.to_csv(path, index=False)
            return str(path)
        except Exception as e:
            log(f"Постобработка {node['id']} не применена: {type(e).__name__}: {e}")
            return None

    def save_journal(self) -> None:
        with self.lock:
            self._save_journal()

    def _save_journal(self) -> None:
        dump_json({"brief": self.brief, "best": self.best and self.best["id"], "tokens": self.tokens,
                   "nodes": [{k: v for k, v in n.items() if k != "code"} for n in self.nodes]},
                  self.work / "journal.json")

    def data_overview(self) -> str:
        """краткий обзор файлов для аналитика"""
        lines = []
        files = [p for p in sorted(self.task_dir.rglob("*")) if p.is_file()
                 and not SERVICE_DIRS & set(p.parts) and p.suffix.lower() in
                 (".csv", ".tsv", ".parquet", ".json", ".xlsx", ".md", ".txt")]
        for p in files[:30]:
            rel = p.relative_to(self.task_dir)
            lines.append(f"## {rel} ({p.stat().st_size / 1e6:.1f} MB)")
            if p.suffix.lower() in (".csv", ".tsv", ".parquet") and p.name != "submission.csv":
                try:
                    df = kit.load(str(rel)) if p.stat().st_size < 3e8 else pd.read_csv(p, nrows=5000)
                    lines.append(f"shape={df.shape}")
                    cols = ", ".join(f"{c}:{t}" for c, t in list(df.dtypes.astype(str).items())[:80])
                    lines.append(f"columns: {cols}" + (" ..." if df.shape[1] > 80 else ""))
                    lines.append(df.head(3).to_string(max_cols=25, max_colwidth=30)[:2500])
                except Exception as e:
                    lines.append(f"(не прочитан: {e})")
        return "\n".join(lines)

    def analyst(self, state: State) -> State:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        task_text = self.task_path.read_text(encoding="utf-8")
        max_steps = 3 if self.fast else 8
        msgs = [SystemMessage(R.ANALYST.format(max_steps=max_steps)),
                HumanMessage(f"# Task description\n{task_text[:12000]}\n\n# Automatic data overview\n"
                             f"{self.data_overview()}")]
        submitted = False
        for step in range(max_steps + 3):
            if self.left() < 0.5 * self.budget and step > 2:
                break
            ai = self.llm(msgs, [RUN_PYTHON, DEFINE_METRIC, SUBMIT_BRIEF], role="analyst")
            if ai is None:
                break
            msgs.append(ai)
            if not ai.tool_calls:
                msgs.append(HumanMessage("Call submit_brief now."))
                continue
            for tc in ai.tool_calls:
                if tc["name"] == "submit_brief":
                    self.brief, submitted = dict(tc["args"]), True
                    msgs.append(ToolMessage("ok", tool_call_id=tc["id"]))
                elif tc["name"] == "define_metric":
                    msgs.append(ToolMessage(self.define_metric(tc["args"]), tool_call_id=tc["id"]))
                elif tc["name"] == "run_python":
                    res = run_code(tc["args"].get("code", ""), self.work, f"explore_{step}", 120, self.task_dir,
                                   max(1, self.n_jobs() // 2), out_limit=3500, cv_path=self.cv_path)
                    self.guard_submission()
                    msgs.append(ToolMessage(format_result(res), tool_call_id=tc["id"]))
                else:
                    msgs.append(ToolMessage("unknown tool", tool_call_id=tc["id"]))
            if submitted:
                break
            if step >= max_steps:
                msgs.append(HumanMessage("Tool budget is over. Call submit_brief now."))
        if not submitted:
            self.brief = self.fallback_brief()
        self.normalize_metric(task_text)
        if self.metric_fn is not None and self.brief.get("metric") not in kit.METRICS:
            self.brief["metric"] = "custom"  # аналитик сам задал метрику
        if self.brief.get("metric") not in kit.METRICS and self.brief.get("metric") != "custom":
            self.brief["metric"] = "custom"
        if self.brief.get("metric") == "custom" and self.metric_fn is not None:
            self.brief["greater_is_better"] = self.metric_meta["greater_is_better"]
            self.brief["metric_note"] = (f"custom metric defined by the analyst and validated by the harness: "
                                         f"{self.metric_meta['description']} — use kit.score('custom', y_true, y_pred)")
        log("Бриф:", json.dumps(self.brief, ensure_ascii=False)[:2000])
        self.setup_cv()
        self.save_journal()
        return {}

    def normalize_metric(self, task_text: str) -> None:
        """привести название метрики из брифа к ключу реестра"""
        m = str(self.brief.get("metric") or "").strip()
        guess = None
        if m not in kit.METRICS and m != "custom":
            norm = m.lower().replace("-", "_").replace(" ", "_")
            guess = norm if norm in kit.METRICS else M.detect_metric(m.lower())
        if (m == "custom" or guess is None) and m not in kit.METRICS and self.metric_fn is None:
            guess = guess or M.detect_metric(task_text)
        if guess in kit.METRICS and guess != m:
            log(f"Метрика брифа «{m}» -> {guess}")
            self.brief["metric"] = guess
        if self.brief.get("metric") in kit.METRICS:  # направление берём из реестра
            self.brief["greater_is_better"] = kit.greater_is_better(self.brief["metric"])

    def resolve(self, name) -> Path | None:
        """найти файл из брифа"""
        if not name or not str(name).strip():
            return None
        p = self.task_dir / str(name).strip()
        if p.is_file():
            return p
        try:
            return kit.find(Path(str(name).strip()).name)
        except FileNotFoundError:
            return None

    def define_metric(self, args: dict) -> str:
        """проверяем метрику аналитика на реальных метках"""
        code = str(args.get("code", ""))
        gib = bool(args.get("greater_is_better", True))
        try:
            ns: dict = {"np": np, "pd": pd}
            exec(compile("import numpy as np\nimport pandas as pd\n" + code, "<metric>", "exec"), ns)
            fn = ns["metric"]
            from automl_agent.core.profiler import _read, find_files
            tr_p = self.resolve(self.brief.get("train_table")) or find_files(self.task_dir)["train"]
            train = _read(tr_p)
            cols = [c.strip() for c in str(args.get("target") or self.brief.get("target") or "").split(",")
                    if c.strip() in train.columns]
            if not cols:
                cols = [c for c in train.columns if c not in (_read(find_files(self.task_dir)["test"]).columns)][:1]
            y = train[cols].dropna().to_numpy()
            y = y[:, 0] if y.shape[1] == 1 else y
            y = y[np.random.default_rng(0).permutation(len(y))[:5000]]
            shuffled = y[np.random.default_rng(1).permutation(len(y))]
            perfect, rnd = float(fn(y, y)), float(fn(y, shuffled))
            if not (np.isfinite(perfect) and np.isfinite(rnd)):
                return f"REJECTED: metric returned non-finite values (perfect={perfect}, shuffled={rnd}); fix and call again"
            if (perfect <= rnd) if gib else (perfect >= rnd):
                return (f"REJECTED: a perfect prediction ({perfect:.5f}) is not better than a shuffled one ({rnd:.5f}) "
                        f"with greater_is_better={gib}; fix the code or the direction and call again")
            (self.work / "metric.py").write_text("import numpy as np\nimport pandas as pd\n\n" + code + "\n",
                                                encoding="utf-8")
            dump_json({"greater_is_better": gib, "description": str(args.get("description", ""))[:500]},
                      self.work / "metric.json")
            self.metric_fn = fn  # в бриф допишем потом
            self.metric_meta = {"greater_is_better": gib, "description": str(args.get("description", ""))[:500]}
            log(f"Метрика из условия принята: perfect={perfect:.5f}, shuffled={rnd:.5f}, greater_is_better={gib}")
            return (f"ACCEPTED: perfect={perfect:.5f}, shuffled={rnd:.5f}. Set metric='custom' in the brief; solutions "
                    f"will be scored with it (kit.score('custom', y_true, y_pred)).")
        except Exception as e:
            return f"REJECTED: {type(e).__name__}: {str(e)[:300]} — fix the code and call define_metric again"

    def setup_cv(self) -> None:
        """строим общие фолды по брифу"""
        b = self.brief
        try:
            from automl_agent.core.profiler import _read, find_files
            tr_p, te_p = self.resolve(b.get("train_table")), self.resolve(b.get("test_table"))
            if tr_p is None or te_p is None:  # бриф неполный — ищем сами
                f = find_files(self.task_dir)
                tr_p, te_p = tr_p or f["train"], te_p or f["test"]
            train = _read(tr_p)
            test = _read(te_p) if te_p is not None else None
            metric, raw = b.get("metric"), str(b.get("target", "")).strip()
            targets = [c.strip() for c in raw.split(",") if c.strip() in train.columns]
            if not targets:
                cands = [c for c in train.columns if test is None or c not in test.columns]
                found = next((c for c in cands if c in raw), cands[0] if len(cands) == 1 else None)
                targets = [found] if found else []
            custom_ok = metric == "custom" and self.metric_fn is not None
            if (metric not in kit.METRICS and not custom_ok) or not targets:
                log(f"Общие фолды не построены (метрика {metric}, таргет {raw}) — сравнение по самооценке")
                return
            target = targets[0]
            clf = (M.METRICS[metric][2] == "classification" if metric in kit.METRICS
                   else str(b.get("task_type")) in ("binary", "multiclass", "multilabel"))
            col = (lambda k: b.get(k) if b.get(k) in train.columns else None)
            # stratified/kfold -> auto, чтобы дубли попали в группы
            scheme = b.get("validation_scheme") or "auto"
            scheme = "auto" if scheme in ("stratified", "kfold") else scheme
            spec_args = (train, test, targets if len(targets) > 1 else target, "classification" if clf else "regression",
                         col("id_col"), col("time_col"))
            try:
                folds, desc = kit.make_folds_spec(*spec_args, col("group_col"), scheme)
            except Exception as e:  # например, групп меньше, чем фолдов
                log(f"Фолды по брифу не построены ({type(e).__name__}: {e}) — автоопределение")
                folds, desc = kit.make_folds_spec(*spec_args, None, "auto")
            labeled = train[targets].notna().all(axis=1).to_numpy()
            mask = np.zeros(len(train), bool)
            for _, va in folds:
                mask[va] = True
            mask &= labeled
            y = train[target].to_numpy() if len(targets) == 1 else train[targets].to_numpy()
            rel = str(tr_p.relative_to(self.task_dir))
            with open(self.cv_path, "wb") as f:
                pickle.dump({"folds": folds, "desc": desc, "n": len(train), "train_table": rel, "metric": metric,
                             "task": "classification" if clf else "regression", "targets": targets,
                             "classes": np.unique(y[labeled]) if clf and len(targets) == 1 else None}, f)
            os.environ["AGENT_CV_FOLDS"] = str(self.cv_path)
            self.cv = {"y": y, "mask": mask, "metric": metric, "clf": clf, "n": len(train), "targets": targets,
                       "classes": np.unique(y[labeled]) if clf and len(targets) == 1 else None}
            if clf and metric == "f1" and len(targets) == 1:
                cls = np.unique(y[labeled])
                pos = M.f1_positive(list(cls), np.searchsorted(cls, y[labeled]))
                if pos is not None:
                    os.environ["AGENT_F1_POS"] = str(pos)
                    log(f"Бинарный F1: положительный класс «{cls[pos]}» (редкий)")
            self.brief["harness_validation"] = (f"{desc}; train table `{rel}` ({len(train)} rows), target "
                                                f"{targets if len(targets) > 1 else '`' + target + '`'}"
                                                f"{' (OOF shape (n, ' + str(len(targets)) + '), this column order)' if len(targets) > 1 else ''}"
                                                f" — kit.cv_folds() returns these folds; OOF must follow these rows")
            log(f"Общие фолды каркаса: {desc}; таблица {rel}, таргет {target}, строк в валидации {mask.sum()}")
        except Exception as e:
            log(f"Общие фолды не построены: {type(e).__name__}: {e}")

    def harness_score(self, oof, post: bool = True) -> float | None:
        """скор решения по OOF на общих фолдах (None — не сравнить). post — после множителей классов"""
        cv = self.cv
        if cv is None or oof is None:
            return None
        try:
            arr = np.load(oof, allow_pickle=True) if isinstance(oof, (str, Path)) else np.asarray(oof)
            if len(arr) != cv["n"]:
                return None
            valid = pd.notna(arr) if arr.ndim == 1 else ~np.isnan(arr.astype(float)).any(1)
            rows = cv["mask"] & np.asarray(valid, bool)
            if rows.sum() < 0.9 * cv["mask"].sum():
                return None
            y, p = cv["y"][rows], arr[rows]
            if cv["metric"] == "custom":
                return float(self.metric_fn(y, p))
            if np.ndim(y) == 2:  # несколько таргетов — среднее
                if p.ndim != 2 or p.shape[1] != y.shape[1]:
                    return None
                return float(np.mean([kit.score(cv["metric"], y[:, j], p[:, j].astype(float)) for j in range(y.shape[1])]))
            if p.ndim == 2:
                if p.shape[1] != len(cv["classes"]):
                    log(f"Оценка каркаса: в OOF {p.shape[1]} столбцов, а классов {len(cv['classes'])}")
                    return None
                p, yc = p.astype(float), np.searchsorted(cv["classes"], y)
                if post and cv["metric"] in kit.METRICS and M.uses_labels(cv["metric"]):
                    from automl_agent.core.ensemble import fit_class_scales
                    p = p * fit_class_scales(p, yc, cv["metric"])
                return float(M.score(cv["metric"], yc, p))
            if not cv["clf"]:
                p = p.astype(float)
            return float(kit.score(cv["metric"], y, p))
        except Exception as e:
            log(f"Оценка каркаса не посчитана: {type(e).__name__}: {e}")
            return None


    def fallback_brief(self) -> dict:
        """аналитик не справился — бриф без LLM"""
        try:
            from automl_agent.core.profiler import _read, detect_task, find_files
            f = find_files(self.task_dir)
            task = detect_task(self.task_path.read_text(encoding="utf-8"), _read(f["train"]), _read(f["test"]),
                               _read(f["sample"]) if f["sample"] else None)
            return {"data_files": f"train={f['train'].name}, test={f['test'].name}", "target": task["target"],
                    "id_col": task["id_col"], "task_type": task["task_type"], "metric": task["metric"],
                    "greater_is_better": kit.greater_is_better(task["metric"]),
                    "submission_format": f"columns {task['output_cols']} ({task['output_mode']})",
                    "validation": "use kit.cv_folds"}
        except Exception:
            return {"data_files": "see overview", "target": "?", "task_type": "other", "metric": "custom",
                    "greater_is_better": True, "submission_format": "like sample_submission",
                    "validation": "use kit.cv_folds"}

    def researcher(self, state: State) -> State:
        from langchain_core.messages import HumanMessage, SystemMessage
        self.check_baseline()
        self.refresh_pipeline_node()
        best = (f"current best: {self.best['id']} score={self.value(self.best)}" if self.best
                else "no working solution yet")
        w = state.get("worker", 0)
        with self.lock:  # пока нет рабочих решений — сначала простой бейзлайн
            agent_ok = [n for n in self.nodes if n["id"] not in ("baseline", "ensemble") and n["status"] == "ok"
                        and n.get("approved")]
            safe_tries = sum(1 for n in self.nodes if n.get("safe"))
            safe_running = any(v.get("safe") for v in self.in_progress.values())
            if not agent_ok and not safe_running and safe_tries < 2:
                plan = dict(R.SAFE_PLAN)
                self.in_progress[w] = plan
                log(f"[w{w}] План: безопасный бейзлайн агентов (страховка)")
                return {"plan": plan, "fix_of": None, "review_round": 0}
        with self.lock:
            others = [f"- worker {k}: {v.get('action')} {v.get('parent') or ''} — {str(v.get('idea'))[:200]}"
                      for k, v in self.in_progress.items() if k != w]
            journal = R.journal_text(self.nodes, self.brief.get("greater_is_better"))
            lessons = R.lessons_text(self.nodes)
            top = self.best_improvable()
            top_code = (f"\n# Code of the best improvable solution {top['id']} (harness {top.get('cmp')})\n"
                        f"```python\n{top['code'][:9000]}\n```\n") if top else ""
        msg = (f"# Task brief\n{R.brief_text(self.brief)}\n\n# Lessons learned\n{lessons}\n\n# Journal\n{journal}\n{best}\n"
               + ("\n# Other team members are working on right now (do something different)\n"
                  + "\n".join(others) + "\n" if others else "")
               + top_code
               + f"Time left: {self.left() / 60:.0f} min; one experiment may take up to {self.exp_limit() / 60:.0f} min.")
        plan = None
        system = R.RESEARCHER.format(min_drafts=MIN_DRAFTS, max_debug=MAX_DEBUG_DEPTH)
        for attempt in range(2):  # план повторяет старый — просим другой
            ai = self.llm([SystemMessage(system), HumanMessage(msg)], [PROPOSE_PLAN], max_tokens=10000,
                          temperature=0.7 + 0.2 * attempt, role="researcher")
            plan = next((tc["args"] for tc in ai.tool_calls if tc["name"] == "propose_plan"), None) if ai else None
            if plan is None and ai is not None:  # всё ушло в рассуждения — повтор без них
                log(f"[w{w}] Исследователь не выдал план — повтор без рассуждений")
                ai = self.llm([SystemMessage(system), HumanMessage(msg)], [PROPOSE_PLAN], max_tokens=6000,
                              temperature=0.7, role="researcher", think=False)
                plan = next((tc["args"] for tc in ai.tool_calls if tc["name"] == "propose_plan"), None) if ai else None
            twin = self.duplicate_plan(plan) if plan else None
            if twin is None:
                break
            log(f"[w{w}] План повторяет {twin} — прошу другой")
            msg += (f"\n\n[harness] Your plan repeats {twin} (same action, parent and idea), which was already tried. "
                    f"Propose a DIFFERENT experiment.")
        if not plan:
            plan = {"action": "draft", "idea": "solid gradient boosting solution following the brief",
                    "steps": "load data, basic preprocessing, LightGBM with the brief's validation, predict test"}
        with self.lock:
            plan = self.apply_policy(plan)
            self.in_progress[w] = plan
        log(f"[w{w}] План: {plan.get('action')} {plan.get('parent') or ''} — {str(plan.get('idea'))[:300]}")
        return {"plan": plan, "fix_of": None, "review_round": 0}

    def duplicate_plan(self, plan: dict) -> str | None:
        """где такой план уже был"""
        norm = (lambda t: " ".join(str(t).lower().split())[:160])
        key = (plan.get("action"), plan.get("parent") or None, norm(plan.get("idea", "")))
        with self.lock:
            for n in self.nodes:
                if (n.get("action"), n.get("parent") or None, norm(n.get("idea", ""))) == key:
                    return n["id"]
            for w, v in self.in_progress.items():
                if (v.get("action"), v.get("parent") or None, norm(v.get("idea", ""))) == key:
                    return f"worker {w}"
        return None

    def best_improvable(self) -> dict | None:
        """лучший рабочий узел с кодом"""
        cands = [n for n in self.nodes if n["status"] == "ok" and n.get("approved") and n.get("code")]
        best = None
        for n in cands:
            if best is None or (self.value(n) is not None and
                                (self.value(best) is None or self.better(self.value(n), self.value(best)))):
                best = n
        return best

    def refresh_pipeline_node(self) -> None:
        """узел pipeline_best: лучший эксперимент конвейера как скрипт для улучшения"""
        work = self.task_dir / "pipeline_work"
        with self.lock:
            try:
                exp = codegen.best_experiment(work)
                if exp is None or self.cv is None:
                    return
                node = next((n for n in self.nodes if n["id"] == "pipeline_best"), None)
                if node is not None and node.get("exp") == exp[0]:
                    return
                from automl_agent.core.profiler import find_files
                pipe_train = find_files(self.task_dir)["train"]
                train_p, test_p = self.resolve(self.brief.get("train_table")), self.resolve(self.brief.get("test_table"))
                if pipe_train is None or train_p is None or pipe_train.resolve() != train_p.resolve() or test_p is None:
                    return
                code = codegen.pipeline_script(work, str(train_p.relative_to(self.task_dir)),
                                               str(test_p.relative_to(self.task_dir)), exp)
                cmp = self.harness_score(work / "exps" / exp[0] / "oof.npy")
                preds, test_proba = self.pipeline_exp_preds(work, exp[0])
                fresh = {"id": "pipeline_best", "action": "tool", "parent": None, "status": "ok", "approved": True,
                         "code": code, "cmp": cmp, "score": exp[2]["score"], "preds": preds, "exp": exp[0],
                         "oof_path": str(work / "exps" / exp[0] / "oof.npy"), "test_proba": test_proba,
                         "idea": f"strongest single experiment of the baseline pipeline ({exp[1].get('hypothesis')}) "
                                 f"as a standalone script — improve it", "lesson": None}
                self.nodes = [n for n in self.nodes if n["id"] != "pipeline_best"] + [fresh]
                log(f"pipeline_best обновлён: эксперимент конвейера {exp[0]}, оценка каркаса {cmp}")
                self._consider(fresh)
            except Exception as e:
                log(f"pipeline_best не обновлён: {type(e).__name__}: {e}")

    def pipeline_exp_preds(self, work: Path, exp_id: str) -> tuple[str | None, str | None]:
        """сабмит и вероятности эксперимента конвейера"""
        try:
            from automl_agent.core import submission
            profile = json.loads((work / "profile.json").read_text())
            with open(work / "data.pkl", "rb") as f:
                test = pickle.load(f)["test"]
            pred = np.load(work / "exps" / exp_id / "test.npy")
            path = self.work / "preds" / "pipeline_best.csv"
            submission.build_frame(pred, test, profile).to_csv(path, index=False)
            proba = None
            if profile["task_type"] == "classification" and pred.ndim == 2 and profile.get("id_col"):
                proba = self.align_test_proba(pred, test[profile["id_col"]], "pipeline_best")
            return str(path), proba
        except Exception as e:
            log(f"Предсказания pipeline_best не собраны: {type(e).__name__}: {e}")
            return None, None

    def apply_policy(self, plan: dict) -> dict:
        """правила поиска поверх LLM (как в AIDE)"""
        byid = {n["id"]: n for n in self.nodes}
        agent = [n for n in self.nodes if n["id"] not in ("baseline", "ensemble")]
        working = [n for n in agent if n["status"] == "ok" and n.get("approved") and n.get("code")]
        drafts = len([n for n in agent if n["action"] == "draft"]) + \
            len([v for v in self.in_progress.values() if v.get("action") == "draft"])
        scored = [n for n in working if self.value(n) is not None]
        best_agent = None
        for n in scored:
            if best_agent is None or self.better(self.value(n), self.value(best_agent)):
                best_agent = n
        act, parent = plan.get("action", "draft"), plan.get("parent") or ""
        node = byid.get(parent)
        why = ""
        strong_start = any(n["id"] == "pipeline_best" for n in working)  # есть сильный старт
        if act != "draft" and not strong_start and len(working) < MIN_DRAFTS and drafts < MIN_DRAFTS + 2:
            act, parent, why = "draft", "", f"рабочих черновиков меньше {MIN_DRAFTS}"
        elif act == "debug" and (node is None or node["status"] == "ok"):
            act, parent, why = ("improve", parent, "узел рабочий — улучшать") if node else ("draft", "", "нет узла")
        elif act == "debug" and self.debug_depth(node) >= MAX_DEBUG_DEPTH:
            act, parent = ("improve", best_agent["id"]) if best_agent else ("draft", "")
            why = f"уже {MAX_DEBUG_DEPTH} исправления подряд в этой ветке"
        elif act == "improve" and (node is None or node["status"] != "ok" or not node.get("code")):
            act, parent = ("improve", best_agent["id"]) if best_agent else ("draft", "")
            why = "улучшать можно только рабочий узел с кодом"
        if why:
            log(f"Политика поиска: {plan.get('action')} {plan.get('parent') or ''} -> {act} {parent} ({why})")
            plan = {**plan, "action": act, "parent": parent,
                    "idea": plan.get("idea", "") + (f" [harness policy: {why}; apply the idea as a {act}]")}
        return plan

    def debug_depth(self, node: dict) -> int:
        byid = {n["id"]: n for n in self.nodes}
        depth = 0
        while node is not None and node["action"] in ("debug", "fix"):
            depth += 1
            node = byid.get(node.get("parent"))
        return depth

    def exp_limit(self) -> float:
        return max(120.0, min(40 * 60, self.left() - 180))

    def engineer(self, state: State) -> State:
        from langchain_core.messages import HumanMessage, SystemMessage
        with self.lock:
            self.node_seq += 1
            node_id = f"n{self.node_seq:03d}"
        max_runs, max_explore = (2, 2) if self.fast else (3, 4)
        limit = self.exp_limit()
        fix_of = state.get("fix_of")
        carry = ""
        if fix_of:  # починка после ревью: контекст + отклонённый код + замечания
            rejected = next(n for n in self.nodes if n["id"] == fix_of)
            node = self.new_node(node_id, "fix", fix_of, rejected["idea"])
            base = self.eng_base[fix_of]
            carry = (f"# Your solution {fix_of} (validation score {rejected['score']}) was REJECTED by the reviewer:\n"
                     f"{rejected.get('review', '')}\n\n# The rejected script\n```python\n{rejected['code'][:14000]}\n```\n"
                     "Fix exactly these problems (keep what is valid), then call run_solution with the COMPLETE "
                     "corrected script. The score may get worse — an honest score is the goal.")
            max_runs, max_explore = 2, 1
        else:
            plan = state["plan"]
            node = self.new_node(node_id, plan.get("action", "draft"), plan.get("parent") or None, str(plan.get("idea", "")))
            if plan.get("safe"):  # простое решение с коротким лимитом
                node["safe"] = True
                limit = min(limit, 12 * 60)
            parent = next((n for n in self.nodes if n["id"] == node["parent"]), None)
            ctx = ""
            if parent is not None and parent.get("code"):
                ctx = (f"\n# Code of {parent['id']} (score={self.value(parent)}, status={parent['status']})\n"
                       f"```python\n{parent['code'][:12000]}\n```\nLast output:\n{parent.get('output', '')[-2500:]}")
                if parent.get("review"):
                    ctx += f"\nReviewer notes on {parent['id']}: {parent['review']}"
            base = [SystemMessage(R.ENGINEER.format(time_limit=int(limit // 60), n_jobs=self.n_jobs(),
                                                    max_runs=max_runs, max_explore=max_explore)),
                    HumanMessage(f"# Task brief\n{R.brief_text(self.brief)}\n\n# Plan ({node['action']})\n"
                                 f"Idea: {plan.get('idea')}\nSteps: {plan.get('steps')}{ctx}")]
        self.engineer_loop(node, base, max_runs, max_explore, limit, carry)
        self.eng_base[node_id] = base
        with self.lock:
            self.nodes.append(node)
        return {"node_id": node_id}

    @staticmethod
    def new_node(node_id: str, action: str, parent: str | None, idea: str) -> dict:
        return {"id": node_id, "action": action, "parent": parent, "idea": idea, "status": "error", "score": None,
                "preds": None, "error": "", "approved": False, "code": ""}

    def engineer_loop(self, node: dict, base: list, max_runs: int, max_explore: int, limit: float,
                      carry: str = "") -> None:
        """инженер пишет скрипт, запускает и чинит. без рассуждений, иначе режется код"""
        from langchain_core.messages import HumanMessage
        node_id = node["id"]
        runs = explores = nudges = 0
        notes: list[str] = []
        last, last_crashed = "", False
        for _ in range(max_runs + max_explore + 2):
            if runs >= max_runs or self.left() < 150:
                break
            parts = []
            if notes:
                parts.append("# Results of your data checks\n" + "\n\n".join(notes[-4:]))
            if carry:
                parts.append(carry)
            if last:
                parts.append(last)
            if nudges:
                parts.append("You did not call a tool. Call run_solution now with the COMPLETE script.")
            msgs = base + ([HumanMessage("\n\n".join(parts))] if parts else [])
            # run_python только для отладки после падения
            tools = [RUN_SOLUTION] + ([RUN_PYTHON] if last_crashed and explores < max_explore else [])
            # после пустого ответа — без рассуждений
            think = os.environ.get("AGENT_ENGINEER_REASONING") == "on" and not last_crashed and not nudges
            ai = self.llm(msgs, tools, max_tokens=24000, temperature=0.3, role="engineer", timeout=420, think=think)
            if ai is None:
                break
            if not ai.tool_calls:
                if runs == 0 and nudges < 2:  # не вызвал инструмент — пинаем
                    nudges += 1
                    continue
                break
            nudges = 0
            for tc in ai.tool_calls:
                if tc["name"] != "run_solution":
                    explores += 1
                    res = run_code(tc["args"].get("code", ""), self.work, f"{node_id}_x{explores}", 120,
                                   self.task_dir, self.n_jobs(), out_limit=3000, cv_path=self.cv_path)
                    self.guard_submission()
                    notes.append(f"```python\n{tc['args'].get('code', '')[:1500]}\n```\n{format_result(res)[:1500]}")
                    continue
                runs += 1
                code = tc["args"].get("code", "")
                digest = hashlib.sha1(code.strip().encode()).hexdigest()
                with self.lock:
                    twin = self.code_runs.get(digest)
                    self.code_runs.setdefault(digest, node_id)
                if twin is not None and twin != node_id:  # такой скрипт уже был
                    last_crashed = True
                    last = (f"[harness] This exact script was already run as {twin} — it was NOT run again. "
                            f"Implement the planned change and call run_solution with the modified COMPLETE script.")
                    log(f"{node_id}: скрипт совпадает с {twin} — повтор не запускаем")
                    continue
                res = run_code(code, self.work, f"{node_id}_r{runs}", min(limit, self.left() - 120), self.task_dir,
                               self.n_jobs(), cv_path=self.cv_path)
                self.guard_submission()
                log(f"{node_id} запуск {runs}: {res['status']} score={res['score']} {res['seconds']}s")
                # без OOF решение не сравнить и не смешать
                ok = (res["status"] == "ok" and res["score"] is not None and res["preds"]
                      and (res["oof"] or self.cv is None))
                if ok or node["status"] != "ok":
                    node.update(code=code, output=res["stdout"][-3000:], seconds=res["seconds"],
                                error="" if ok else (res["stderr"] or res["stdout"])[-800:],
                                status="ok" if ok else "error", score=res["score"] if ok else None,
                                preds=res["preds"] if ok else None)
                    if ok:  # копия, следующий запуск перезапишет
                        dst = self.work / "preds" / f"{node_id}.csv"
                        shutil.copy(res["preds"], dst)
                        node["preds"] = str(dst)
                        node["cmp"] = None
                        if res.get("oof"):
                            dst = self.work / "preds" / f"{node_id}_oof.npy"
                            shutil.copy(res["oof"], dst)
                            node["oof_path"] = str(dst)
                            node["cmp"] = self.harness_score(dst)
                        if res.get("test_proba"):
                            dst = self.work / "preds" / f"{node_id}_test_proba.npy"
                            shutil.copy(res["test_proba"], dst)
                            node["test_proba"] = str(dst)
                        log(f"{node_id}: оценка каркаса на общих фолдах = {node['cmp']} (самооценка {node['score']})")
                note = ""
                if res["status"] == "ok" and not ok:
                    note = ("\n[harness] This is NOT a complete solution: "
                            + ("no kit.report(score) call; " if res["score"] is None else "")
                            + ("no kit.save_predictions(df) call; " if not res["preds"] else "")
                            + ("no kit.save_oof(oof) call (needed to compare solutions); " if not res["oof"] else "")
                            + "the next run_solution must train, validate, predict test and make these calls.")
                last_crashed = not ok
                last = (f"# Your previous script (run {runs})\n```python\n{code[:14000]}\n```\n# Its result\n"
                        f"{format_result(res)[:4000]}{note}\n"
                        + ("Fix the problem and call run_solution with the COMPLETE corrected script." if not ok else ""))
            if node["status"] == "ok":
                break
        if node["status"] != "ok":  # урок из упавшей попытки
            err = (node.get("error") or "no successful run").strip().splitlines()
            node["lesson"] = f"FAILED ({node['action']}): {err[-1][:160] if err else 'no run'}"

    def reviewer(self, state: State) -> State:
        from langchain_core.messages import HumanMessage, SystemMessage
        node = next(n for n in self.nodes if n["id"] == state["node_id"])
        if node["status"] != "ok":
            return {"fix_of": None}  # упавшее не ревьюим
        parent = next((n for n in self.nodes if n["id"] == node.get("parent")), None)
        prev_txt = ""
        if parent is not None and node["action"] == "fix":
            prev_txt = f"\n# This is a fix of {parent['id']}, previously rejected for:\n{parent.get('review', '')}\n"
        elif parent is not None:
            prev_txt = f"\n# Parent {parent['id']}: harness score {parent.get('cmp')}; idea: {parent['idea'][:300]}\n"
        msg = (f"# Task brief\n{R.brief_text(self.brief)}\n{prev_txt}\n# Idea\n{node['idea']}\n\n# Code\n```python\n"
               f"{node['code'][:14000]}\n```\n# Output\n{node.get('output', '')[-3000:]}\n"
               f"Self-reported score: {node['score']}; harness score on shared folds: {node.get('cmp')}")
        ai = self.llm([SystemMessage(R.REVIEWER), HumanMessage(msg)], [REVIEW], max_tokens=10000, temperature=0.2,
                      role="reviewer")
        verdict = next((tc["args"] for tc in ai.tool_calls if tc["name"] == "review"), None) if ai else None
        if verdict is None and ai is not None:  # нет вердикта — повтор без рассуждений
            ai = self.llm([SystemMessage(R.REVIEWER), HumanMessage(msg)], [REVIEW], max_tokens=4000, temperature=0.2,
                          role="reviewer", think=False)
            verdict = next((tc["args"] for tc in ai.tool_calls if tc["name"] == "review"), None) if ai else None
        node["approved"] = True if verdict is None else bool(verdict.get("approve", True))
        node["review"] = "" if verdict is None else str(verdict.get("issues", ""))
        if verdict is not None and verdict.get("lesson"):
            node["lesson"] = str(verdict["lesson"])[:300]
        log(f"Ревью {node['id']}: {'OK' if node['approved'] else 'ОТКЛОНЁН'} {node['review'][:300]}")
        rounds = state.get("review_round", 0)
        if not node["approved"] and rounds < MAX_REVIEW_FIXES and self.left() > 10 * 60:
            log(f"{node['id']} отправлен инженеру на исправление (раунд {rounds + 1}/{MAX_REVIEW_FIXES})")
            return {"fix_of": node["id"], "review_round": rounds + 1}
        return {"fix_of": None}

    def select(self, state: State) -> State:
        node = next(n for n in self.nodes if n["id"] == state["node_id"])
        with self.lock:
            self.in_progress.pop(state.get("worker", 0), None)
            self.iterations += 1
        self.consider(node)
        self.check_baseline()
        self.try_ensemble()
        self.save_journal()
        return {}

    def align_test_proba(self, proba: np.ndarray, ids: pd.Series, name: str = "baseline") -> str | None:
        """вероятности в порядке sample_submission"""
        sample = kit.sample_submission()
        if sample is None or len(proba) != len(sample):
            return None
        order = pd.Series(np.arange(len(ids)), index=pd.Index(ids.to_numpy()))
        try:
            proba = proba[order.loc[sample[sample.columns[0]]].to_numpy()]
        except KeyError:
            return None
        path = self.work / "preds" / f"{name}_test_proba.npy"
        np.save(path, proba)
        return str(path)

    def member_arrays(self, node: dict, sample: pd.DataFrame):
        """что можно смешивать из узла: num / proba / None"""
        try:
            oof = np.load(node["oof_path"], allow_pickle=True)
            oof = oof.astype(float)
        except (KeyError, ValueError, TypeError, OSError):
            return None  # нет OOF или там метки
        preds = pd.read_csv(node["preds"])
        id_col, cols = sample.columns[0], list(sample.columns[1:])
        if set(preds[id_col]) != set(sample[id_col]):
            return None
        vals = preds.set_index(id_col).loc[sample[id_col], cols]
        numeric = all(pd.api.types.is_float_dtype(vals[c]) for c in cols)
        labels_metric = self.cv["metric"] in kit.METRICS and M.uses_labels(self.cv["metric"])
        if not self.cv["clf"] and numeric and oof.ndim == 1 and len(cols) == 1:
            return "num", oof, vals.to_numpy(float)[:, 0]
        if not self.cv["clf"] and numeric and oof.ndim == 2 and oof.shape[1] == len(cols):
            return "num", oof, vals.to_numpy(float)  # несколько таргетов
        if self.cv["clf"] and numeric and oof.ndim == 2 and oof.shape[1] == len(cols):
            return "num", oof, vals.to_numpy(float)  # сабмит — вероятности по классам
        if self.cv["clf"] and numeric and oof.ndim == 1 and len(cols) == 1 and not labels_metric:
            return "num", oof, vals.to_numpy(float)[:, 0]  # бинарка, вероятность класса 1
        if self.cv["clf"] and labels_metric and oof.ndim == 2 and node.get("test_proba") and len(cols) == 1:
            tp = np.load(node["test_proba"])
            if tp.shape == (len(sample), oof.shape[1]):
                return "proba", oof, tp
        return None

    def pipeline_members(self, sample: pd.DataFrame) -> list:
        """эксперименты конвейера тоже идут в ансамбль"""
        work = self.task_dir / "pipeline_work"
        out = []
        try:
            profile = json.loads((work / "profile.json").read_text())
            with open(work / "data.pkl", "rb") as f:
                ids = pickle.load(f)["test"][profile["id_col"]]
            order = pd.Series(np.arange(len(ids)), index=pd.Index(ids.to_numpy())).loc[sample[sample.columns[0]]].to_numpy()
        except Exception:  # конвейер ещё не стартовал или не справился
            return out
        n_cols = len(sample.columns) - 1
        for d in sorted((work / "exps").glob("e*")):
            try:
                if json.loads((d / "result.json").read_text()).get("status") != "ok":
                    continue
                oof, test = np.load(d / "oof.npy"), np.load(d / "test.npy")[order]
            except (OSError, ValueError, KeyError, IndexError):
                continue
            cmp = self.harness_score(oof, post=False)  # только отсеять несравнимые
            if cmp is None:
                continue
            node = {"id": f"pipe:{d.name}", "cmp": cmp}
            if not self.cv["clf"] and oof.ndim == 1 and n_cols == 1:
                out.append((node, "num", oof, test))
            elif oof.ndim == 2 and n_cols == oof.shape[1]:
                out.append((node, "num", oof, test))       # сабмит — вероятности по классам
            elif oof.ndim == 2 and n_cols == 1 and self.cv["metric"] in kit.METRICS and M.uses_labels(self.cv["metric"]):
                out.append((node, "proba", oof, test))     # сабмит — метки
            elif oof.ndim == 2 and n_cols == 1 and oof.shape[1] == 2:
                out.append((node, "num", oof[:, 1], test[:, 1]))  # бинарка
        return out

    def blend_scorer(self):
        """быстрый скорер для поиска ансамбля"""
        cv = self.cv
        if (cv is None or not cv["clf"] or cv["classes"] is None or np.ndim(cv["y"]) != 1
                or cv["metric"] not in ("f1_macro", "accuracy", "f1_micro", "balanced_accuracy")):
            return lambda arr: self.harness_score(arr, post=False)
        from automl_agent.core.ensemble import _fast_score
        mask, k, metric = cv["mask"], len(cv["classes"]), cv["metric"]
        codes = np.full(cv["n"], -1)
        codes[mask] = np.searchsorted(cv["classes"], cv["y"][mask])
        need = 0.9 * mask.sum()

        def score(arr):
            arr = np.asarray(arr)
            if arr.ndim != 2 or len(arr) != cv["n"] or arr.shape[1] != k:
                return self.harness_score(arr, post=False)
            rows = mask & ~np.isnan(arr).any(1)
            return float(_fast_score(metric, codes[rows], arr[rows])) if rows.sum() >= need else None
        return score

    def try_ensemble(self) -> None:
        """ансамбль решений по OOF, пишем только если лучше одиночного"""
        with self.lock:
            if self.cv is None:
                return
            sample = kit.sample_submission()
            cands = [n for n in self.nodes if n["id"] != "ensemble" and n["status"] == "ok" and n.get("approved")
                     and n.get("cmp") is not None and n.get("oof_path") and n.get("preds")]
            if sample is None:
                return
            pipe = self.pipeline_members(sample)
            key = (tuple(sorted(n["id"] for n in cands)), tuple(sorted(m[0]["id"] for m in pipe)))
            if key == self.ens_key or len(cands) + len(pipe) < 2:
                return
            self.ens_key = key
            groups: dict[str, list] = {}
            for n in cands:
                arr = self.member_arrays(n, sample)
                if arr is not None:
                    groups.setdefault(arr[0], []).append((n, arr[1], arr[2]))
            for n, kind, oof, test in pipe:
                groups.setdefault(kind, []).append((n, oof, test))
            if not groups:
                return
            kind, members = max(groups.items(), key=lambda kv: len(kv[1]))
            if len(members) < 2:
                return
            fast = self.blend_scorer()
            scores = [fast(o) for _, o, _ in members]
            ok = [i for i, sc in enumerate(scores) if sc is not None]
            if len(ok) < 2:
                return
            best_i = ok[0]
            for i in ok:
                if self.better(scores[i], scores[best_i]):
                    best_i = i

            def greedy(pool):
                """жадный отбор в pool"""
                b = pool[0]
                for i in pool:
                    if self.better(scores[i], scores[b]):
                        b = i
                cnt = np.zeros(len(members))
                cnt[b] = 1
                cur, cs = members[b][1].copy(), scores[b]
                for step in range(1, 25):
                    cand = [(sc, i) for i in pool
                            if (sc := fast((cur * step + members[i][1]) / (step + 1)))
                            is not None]
                    if not cand:
                        break
                    sc, i = cand[0]
                    for c in cand[1:]:
                        if self.better(c[0], sc):
                            sc, i = c
                    if not self.better(sc, cs):
                        break
                    cur, cs = (cur * step + members[i][1]) / (step + 1), sc
                    cnt[i] += 1
                return cnt / cnt.sum()

            # бэггинг отбора: 20 раз на половине участников
            rng = np.random.default_rng(0)
            weights = np.zeros(len(members))
            bags = 1 if len(ok) <= 2 else 20
            for _ in range(bags):
                pool = ok if bags == 1 else list(rng.choice(ok, size=max(2, len(ok) // 2), replace=False))
                weights += greedy(pool) / bags
            cur = sum(w * members[i][1] for i, w in enumerate(weights) if w > 0)
            cur_score = self.harness_score(cur)  # после множителей, как у узлов
            single = max((members[i][0].get("cmp") for i in ok if members[i][0].get("cmp") is not None),
                         key=lambda v: v if self.better(1, 0) else -v, default=None)
            if cur_score is None:
                return
            if single is not None:  # тоже после множителей
                scores[best_i] = single if self.better(single, scores[best_i]) else scores[best_i]
            if ((weights > 0).sum() < 2 or not self.better(cur_score, scores[best_i]) or
                    abs(cur_score - scores[best_i]) < 1e-4 * max(abs(scores[best_i]), 1e-3)):
                return
            test = sum(w * t for w, (_, _, t) in zip(weights, members))
            out = sample.copy()
            cols = list(sample.columns[1:])
            post = ""
            if kind == "proba" and self.cv["metric"] in kit.METRICS and M.uses_labels(self.cv["metric"]):
                # множители классов по смеси
                test = test * self.class_scales(cur)
                post = ", множители классов"
            if kind == "proba":
                out[cols[0]] = self.cv["classes"][np.asarray(test).argmax(1)]
            elif np.ndim(test) == 1:
                out[cols[0]] = test
            else:
                out[cols] = test
            path = self.work / "preds" / "ensemble.csv"
            out.to_csv(path, index=False)
            mix = {members[i][0]["id"]: round(float(weights[i]), 3) for i in range(len(members)) if weights[i] > 0}
            old = next((n for n in self.nodes if n["id"] == "ensemble"), None)
            if old is not None and (old.get("mix") == mix or not self.better(cur_score, old["cmp"])):
                return  # ничего нового
            # новый объект, иначе сравнивали бы сам с собой
            node = {"id": "ensemble", "action": "ensemble", "parent": None, "approved": True, "status": "ok"}
            self.nodes = [n for n in self.nodes if n["id"] != "ensemble"] + [node]
            node.update(idea=f"OOF ensemble selection of team solutions {mix}", cmp=cur_score, score=cur_score, mix=mix,
                        preds=str(path), lesson=f"ensemble {mix}: harness {cur_score:.5f} vs best single "
                                                f"{scores[best_i]:.5f}")
            log(f"Ансамбль узлов {mix}: оценка каркаса {cur_score:.5f} (лучший одиночный {scores[best_i]:.5f}){post}")
            self._consider(node)

    def finalize(self, state: State) -> State:
        if self.baseline_proc is not None and self.baseline_proc.poll() is None:
            wait = max(0.0, self.left() - 60)
            try:
                self.baseline_proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                os.killpg(self.baseline_proc.pid, 9)
        self.check_baseline()
        self.try_ensemble()
        self.guard_submission()  # в итоге — наш сабмит, а не агентский
        if not self.sub_path.exists():
            sample = kit.sample_submission()
            if sample is not None:
                sample.to_csv(self.sub_path, index=False)
                log("Крайний случай: записан sample_submission")
        self.save_journal()
        log(f"Готово. Лучший: {self.best and self.best['id']} оценка={self.best and self.value(self.best)}, "
            f"узлов: {len(self.nodes)}, токенов: {self.tokens}")
        return {}

    def keep_going(self) -> bool:
        with self.lock:
            if self.fast and self.iterations + len(self.in_progress) >= 1:
                return False
        return self.left() > 8 * 60

    def workers(self, state: State) -> State:
        """параллельные ветки, пока есть время"""
        iteration = self.build_iteration()

        def worker(w: int) -> None:
            while self.keep_going():
                try:
                    iteration.invoke({"worker": w}, config={"recursion_limit": 100})
                except Exception:  # ветка не должна ронять остальные
                    log(f"[w{w}] ошибка итерации:\n" + traceback.format_exc())
                    with self.lock:
                        self.in_progress.pop(w, None)
                    time.sleep(5)

        threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(self.n_workers)]
        for i, t in enumerate(threads):
            t.start()
            if i == 0 and len(threads) > 1:
                time.sleep(20)  # вторая стартует позже, чтобы видеть план первой
        for t in threads:
            t.join(timeout=max(1.0, self.left() + 60))
        return {}

    def build_iteration(self):
        """одна итерация: исследователь -> инженер -> ревьюер -> выбор"""
        from langgraph.graph import END, START, StateGraph
        g = StateGraph(State)
        for name in ("researcher", "engineer", "reviewer", "select"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "researcher")
        g.add_edge("researcher", "engineer")
        g.add_edge("engineer", "reviewer")
        g.add_conditional_edges("reviewer", lambda st: "engineer" if st.get("fix_of") else "select",
                                {"engineer": "engineer", "select": "select"})
        g.add_edge("select", END)
        return g.compile()

    def build(self):
        """аналитик -> ветки -> финал"""
        from langgraph.graph import END, START, StateGraph
        g = StateGraph(State)
        for name in ("analyst", "workers", "finalize"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "analyst")
        g.add_edge("analyst", "workers")
        g.add_edge("workers", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    def run(self) -> None:
        self.start_baseline()
        try:
            self.build().invoke({}, config={"recursion_limit": 100})
        except Exception:
            log("КРИТИЧЕСКАЯ ОШИБКА графа:\n" + traceback.format_exc())
            try:
                self.finalize({})
            except Exception:
                log("Финализация не удалась:\n" + traceback.format_exc())
