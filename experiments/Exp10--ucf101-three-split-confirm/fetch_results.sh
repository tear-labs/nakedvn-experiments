#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs runs
uv run modal app list --json > logs/_modal_apps.json
uv run python - logs/_modal_apps.json <<'PY'
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path
grouped = defaultdict(list)
apps = sorted(json.loads(Path(sys.argv[1]).read_text()), key=lambda app: app.get("created_at") or "", reverse=True)
for app in apps:
    desc = app.get("description") or ""
    if desc.startswith("paper-exp10-"):
        run = desc.removeprefix("paper-exp10-")
        grouped[run].append(app)
for run, candidates in grouped.items():
    newest = ""
    selected = ""
    for index, app in enumerate(candidates):
        out = subprocess.check_output(
            ["uv", "run", "modal", "app", "logs", app["app_id"]], text=True
        )
        if index == 0:
            newest = out
        if "FINAL_JSON " in out:
            selected = out
            break
    Path("logs", f"{run}.log").write_text(selected or newest, encoding="utf-8")
PY
rm -f logs/_modal_apps.json
uv run python collect_results.py
uv run python analyze.py
