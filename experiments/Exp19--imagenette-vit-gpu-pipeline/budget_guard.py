"""Idempotent hard-cap reservation ledger for detached Exp19 jobs."""
import argparse, json
from pathlib import Path
BASE = Path(__file__).resolve().parent
LEDGER = BASE / "logs" / "_budget_reservations.json"
p = argparse.ArgumentParser(); p.add_argument("--cap", type=float, required=True); p.add_argument("--reserve", type=float, required=True); p.add_argument("--run", required=True); a = p.parse_args()
ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
if a.run not in ledger:
    total = sum(map(float, ledger.values()))
    if total + a.reserve > a.cap + 1e-9: raise SystemExit(f"budget refusal: ${total:.2f} + ${a.reserve:.2f} > ${a.cap:.2f}")
    ledger[a.run] = a.reserve; LEDGER.parent.mkdir(exist_ok=True); LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
print(f"reservation {a.run}: ${float(ledger[a.run]):.2f}; total ${sum(map(float, ledger.values())):.2f}/${a.cap:.2f}")
