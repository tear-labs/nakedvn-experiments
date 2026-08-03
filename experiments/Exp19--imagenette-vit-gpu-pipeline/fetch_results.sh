#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs runs
uv run modal app list --json > logs/_modal_apps.json
uv run python - logs/_modal_apps.json <<'PY'
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path
groups=defaultdict(list)
for app in sorted(json.loads(Path(sys.argv[1]).read_text()), key=lambda x:x.get("created_at") or "", reverse=True):
    desc=app.get("description") or ""
    if desc.startswith("paper-exp19-"): groups[desc.removeprefix("paper-exp19-")].append(app)
for run, apps in groups.items():
    newest=""; complete=""
    for i, app in enumerate(apps):
        out=subprocess.check_output(["uv","run","modal","app","logs",app["app_id"]], text=True)
        if i == 0: newest=out
        if "[FINAL]" in out: complete=out; break
    Path("logs",f"{run}.log").write_text(complete or newest)
# Detached app logs may be retention-truncated. Preserve complete tee'd launch
# streams when the local client stayed attached through the final marker.
launches=[]
for path in sorted(Path("logs").glob("_launch_*.out")):
    text=path.read_text(encoding="utf-8", errors="replace")
    if "[FINAL]" in text: launches.append(text)
Path("logs", "local_launches.log").write_text("\n".join(launches), encoding="utf-8")
PY
rm -f logs/_modal_apps.json
uv run python collect_results.py
