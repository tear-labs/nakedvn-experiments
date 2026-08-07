"""Run every experiment's local tests without mixing their module namespaces."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent


def main() -> None:
    test_directories = sorted(
        {test_file.parent for test_file in EXPERIMENTS.glob("Exp*/test_*.py")}
    )
    if not test_directories:
        raise SystemExit("No experiment tests found")

    for directory in test_directories:
        tests = sorted(test_file.name for test_file in directory.glob("test_*.py"))
        print(f"\n== {directory.name} ==", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pytest", *tests],
            cwd=directory,
            check=True,
        )

    print(f"\nPassed all tests in {len(test_directories)} experiment directories.")


if __name__ == "__main__":
    main()
