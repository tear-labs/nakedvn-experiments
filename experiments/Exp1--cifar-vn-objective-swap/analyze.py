"""Regenerate and print Exp1's paper-facing result table."""
from collect_results import main


if __name__ == "__main__":
    main()
    print((__import__("pathlib").Path(__file__).resolve().parent / "RESULTS.md").read_text())
