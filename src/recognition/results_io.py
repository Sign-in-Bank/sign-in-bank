"""실험 결과를 E0 공통 형식의 CSV에 한 값당 한 줄로 쌓는다."""
import datetime
import subprocess
from pathlib import Path

from src.utils import read_csv, write_csv

COLUMNS = ["date", "exp", "condition", "model", "train_data", "eval_split",
           "metric", "value", "n", "seed", "commit", "note"]


def current_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def append_results(path, metrics, **common):
    rows = read_csv(path)[1] if Path(path).is_file() else []
    base = {c: "" for c in COLUMNS}
    base.update(date=datetime.date.today().isoformat(), commit=current_commit())
    base.update(common)
    for name, value in metrics.items():
        rows.append({**base, "metric": name, "value": round(float(value), 4)})
    write_csv(path, COLUMNS, rows)
