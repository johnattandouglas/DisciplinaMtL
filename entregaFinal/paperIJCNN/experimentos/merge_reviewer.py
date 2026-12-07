"""Merge the per-task outputs of reviewer_checks.py (run with --tag _TASK) into the files that tabelas.py reads.

Run from experimentos/: python merge_reviewer.py
Writes resultados/reviewer_tasks.csv and reviewer_checks.txt (five meta-tasks of the paper, in DEFAULT_TASKS order)
and resultados/reviewer_tasks_HPOB.csv and reviewer_checks_HPOB.txt (three HPO-B spaces). The previous merged files
are copied to resultados_old/ with the suffix _pre_metabu first.
"""
import shutil
from pathlib import Path

import pandas as pd

R, OLD = Path("resultados"), Path("resultados_old")
OLD.mkdir(exist_ok=True)
GROUPS = {"": ["HPO", "TABZILLA", "PIPES", "IR", "SCALING"], "_HPOB": ["HPOB5527", "HPOB5965", "HPOB5971"]}
for suffix, tasks in GROUPS.items():
    for name in (f"reviewer_tasks{suffix}.csv", f"reviewer_checks{suffix}.txt"):
        if (R / name).exists():
            shutil.copy2(R / name, OLD / name.replace(".", "_pre_metabu.", 1))
    df = pd.concat([pd.read_csv(R / f"reviewer_tasks_{t}.csv") for t in tasks], ignore_index=True)
    assert list(df["task"]) == tasks, list(df["task"])
    df.to_csv(R / f"reviewer_tasks{suffix}.csv", index=False)
    txt = "\n".join((R / f"reviewer_checks_{t}.txt").read_text(encoding="utf-8").rstrip() for t in tasks)
    (R / f"reviewer_checks{suffix}.txt").write_text(txt + "\n", encoding="utf-8")
    print(suffix or "main", len(df), "tasks merged")
