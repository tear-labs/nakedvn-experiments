"""Conservative per-folder compute reservation guard for detached Modal jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
LEDGER = BASE / "logs" / "_budget_reservations.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--reserve", type=float, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    if args.run in ledger:
        print(f"already reserved {args.run}: ${ledger[args.run]:.2f}")
        return
    total = sum(float(value) for value in ledger.values())
    if total + args.reserve > args.cap + 1e-9:
        raise SystemExit(
            f"budget refusal: ${total:.2f} reserved + ${args.reserve:.2f} > ${args.cap:.2f}"
        )
    ledger[args.run] = args.reserve
    LEDGER.parent.mkdir(exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    print(
        f"reserved ${args.reserve:.2f} for {args.run}; total ${total + args.reserve:.2f}/${args.cap:.2f}"
    )


if __name__ == "__main__":
    main()
