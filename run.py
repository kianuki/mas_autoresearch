"""Точка входа агента.
    OPENAI_API_KEY=... OPENAI_MODEL=... [OPENAI_BASE_URL=...] python run.py path/to/task.md
"""

import os
import sys
import time
import traceback
import warnings
from pathlib import Path

START_TIME = time.time()
warnings.filterwarnings("ignore", message=".*allowed_objects.*")  # шум LangGraph в логах


def main() -> None:
    task_path = Path(sys.argv[1] if len(sys.argv) > 1 else "task.md").resolve()
    engine = os.environ.get("AGENT_ENGINE", "mas")
    if not (os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL")):
        engine = "pipeline"  # без LLM думать нечем
    if engine == "mas":
        try:
            from automl_agent.mas.graph import MAS
            MAS(task_path, start_time=START_TIME).run()
            return
        except Exception:
            traceback.print_exc()
            os.environ.setdefault("AGENT_TIME_BUDGET", "9000")  # бюджет MAS по умолчанию
    from automl_agent.pipeline.orchestrator import Pipeline
    Pipeline(task_path, start_time=START_TIME).run()


if __name__ == "__main__":
    main()
