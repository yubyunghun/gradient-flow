"""Run every numbered experiment in order and regenerate figures/."""

import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(HERE))
    scripts = sorted(HERE.glob("[0-9][0-9]_*.py"))
    for script in scripts:
        start = time.perf_counter()
        print(f"--- {script.name}")
        runpy.run_path(str(script), run_name="__main__")
        print(f"    ({time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    main()
