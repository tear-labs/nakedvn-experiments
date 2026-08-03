#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs runs

APP_LIST_JSON="logs/_modal_apps.json"
uv run modal app list --json > "${APP_LIST_JSON}"

uv run python - "${APP_LIST_JSON}" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

apps = json.loads(Path(sys.argv[1]).read_text())
base = Path("logs")
for app in apps:
    desc = app.get("description") or ""
    if not desc.startswith("paper-exp36-"):
        continue
    run = desc.removeprefix("paper-exp36-").replace("-", "_")
    app_id = app["app_id"]
    print(f"[fetch] {run} ({app_id})")
    out = subprocess.check_output(["uv", "run", "modal", "app", "logs", app_id], text=True)
    (base / f"{run}.log").write_text(out, encoding="utf-8")
PY

rm -f "${APP_LIST_JSON}"
uv run python collect_results.py
uv run python analyze.py
