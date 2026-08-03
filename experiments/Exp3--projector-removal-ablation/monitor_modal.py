"""Poll historical Paper Exp36 Modal apps for active Exp3 provenance."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parent
OUT = BASE / "logs" / "_monitor"
SUMMARY_MD = OUT / "ongoing.md"
SUMMARY_JSON = OUT / "latest.json"
APP_PREFIX = "paper-exp36-"
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@dataclass
class RunStatus:
    run: str
    app_id: str
    state: str
    status: str = "starting"
    progress: str = ""
    last_epoch: str = ""
    online_acc: str = ""
    align: str = ""
    entropy: str = ""
    ckpt_epoch: str = ""
    ckpt_p100: str = ""
    ckpt_knn20: str = ""
    ckpt_c100_probe: str = ""
    ckpt_c100_mlp_probe: str = ""
    final_p100: str = ""
    final_knn20: str = ""
    final_c100_probe: str = ""
    final_c100_mlp_probe: str = ""
    final_eff_rank: str = ""
    error: str = ""

    @property
    def complete(self) -> bool:
        return all(_is_float(x) for x in (self.final_p100, self.final_knn20, self.final_c100_probe, self.final_c100_mlp_probe))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _clean(text: str) -> str:
    return ANSI_RE.sub("", text).replace("\r", "\n")


def _is_float(x: str) -> bool:
    try:
        v = float(x)
    except Exception:
        return False
    return not math.isnan(v)


def _fmt(x: str, digits: int = 4) -> str:
    return f"{float(x):.{digits}f}" if _is_float(x) else "-"


def _metric(key: str, line: str) -> str:
    m = re.search(rf"\b{re.escape(key)}=([0-9.eE+-]+)", line)
    return m.group(1) if m else ""


def _resolve_apps(timeout_s: int) -> list[tuple[str, str, str]]:
    proc = subprocess.run(
        ["timeout", str(timeout_s), "uv", "run", "modal", "app", "list", "--json"],
        cwd=BASE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 124):
        raise RuntimeError(f"modal app list exit={proc.returncode}: {proc.stdout[-500:]}")
    apps = json.loads(proc.stdout)
    out = []
    for app in apps:
        desc = app.get("description") or ""
        if not desc.startswith(APP_PREFIX):
            continue
        run = desc.removeprefix(APP_PREFIX).replace("-", "_")
        out.append((run, app["app_id"], app.get("state") or ""))
    return sorted(out)


def _fetch_log(run: str, app_id: str, state: str, timeout_s: int, tail: int) -> RunStatus:
    cmd = ["timeout", str(timeout_s), "uv", "run", "modal", "app", "logs", "--tail", str(tail), app_id]
    proc = subprocess.run(cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    text = _clean(proc.stdout)
    err = "" if proc.returncode in (0, 124) else f"modal logs exit={proc.returncode}"
    return _parse(run, app_id, state, text, err)


def _parse(run: str, app_id: str, state: str, text: str, err: str) -> RunStatus:
    status = RunStatus(run=run, app_id=app_id, state=state, error=err)
    for line in (line.strip() for line in text.splitlines() if line.strip()):
        progress = re.search(r"Epoch\s+([0-9]+):\s+([0-9]+)%.*?([0-9]+)/([0-9]+)", line)
        if progress:
            epoch, pct, step, total = progress.groups()
            status.progress = f"epoch {epoch} {pct}% ({step}/{total})"
            status.status = "training"

        if line.startswith("[epoch "):
            m = re.search(r"\[epoch ([0-9]+)\]", line)
            if m:
                status.last_epoch = m.group(1)
                status.online_acc = _metric("online_acc", line)
                status.align = _metric("align", line)
                status.entropy = _metric("entropy", line)
                status.status = "epoch-complete"

        if line.startswith("[FROZEN-EVAL] "):
            status.ckpt_epoch = _metric("epoch", line)
            status.ckpt_p100 = _metric("p100", line)
            status.ckpt_knn20 = _metric("knn20", line)
            status.ckpt_c100_probe = _metric("c100_probe", line)
            status.ckpt_c100_mlp_probe = _metric("c100_mlp_probe", line)

        if line.startswith("[FINAL] "):
            status.final_p100 = _metric("p100", line)
            status.final_knn20 = _metric("knn20", line)
            status.final_c100_probe = _metric("c100_probe", line)
            status.final_c100_mlp_probe = _metric("c100_mlp_probe", line)
            status.final_eff_rank = _metric("eff_rank", line)

    if status.complete:
        status.status = "final-complete"
    elif err:
        status.status = "log-error"
    elif state == "stopped" and status.status != "starting":
        status.status = "stopped-incomplete"
    return status


def _write_snapshot(stamp: str, statuses: list[RunStatus]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    lines = [
        f"\n## {stamp}",
        "",
        "| run | state | status | progress | last ep | online | align | H | ckpt p100/k20/C100 lin/MLP | final p100/k20/C100 lin/MLP |",
        "|-----|-------|--------|----------|--------:|-------:|------:|--:|------------------------:|------------------------:|",
    ]
    for s in sorted(statuses, key=lambda x: x.run):
        rows.append(s.__dict__ | {"complete": s.complete})
        ckpt = "-"
        if s.ckpt_epoch:
            ckpt = f"e{s.ckpt_epoch} {_fmt(s.ckpt_p100)}/{_fmt(s.ckpt_knn20)}/{_fmt(s.ckpt_c100_probe)}/{_fmt(s.ckpt_c100_mlp_probe)}"
        final = "-" if not s.complete else f"{_fmt(s.final_p100)}/{_fmt(s.final_knn20)}/{_fmt(s.final_c100_probe)}/{_fmt(s.final_c100_mlp_probe)}"
        lines.append(
            f"| `{s.run}` | {s.state or '-'} | {s.status} | {s.progress or '-'} | {s.last_epoch or '-'} | "
            f"{_fmt(s.online_acc)} | {_fmt(s.align)} | {_fmt(s.entropy)} | {ckpt} | {final} |"
        )
    with SUMMARY_MD.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    SUMMARY_JSON.write_text(json.dumps({"timestamp": stamp, "runs": rows}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=180)
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--tail", type=int, default=2000)
    parser.add_argument("--max-polls", type=int, default=240)
    args = parser.parse_args()

    for poll in range(max(1, args.max_polls)):
        stamp = _now()
        apps = _resolve_apps(args.timeout)
        with futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(apps)))) as pool:
            statuses = list(pool.map(lambda a: _fetch_log(*a, args.timeout, args.tail), apps))
        _write_snapshot(stamp, statuses)
        complete = sum(s.complete for s in statuses)
        print(f"[{stamp}] monitor poll {poll + 1}: {complete}/{len(statuses)} final-complete", flush=True)
        if statuses and complete == len(statuses):
            return
        if poll + 1 < args.max_polls:
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
