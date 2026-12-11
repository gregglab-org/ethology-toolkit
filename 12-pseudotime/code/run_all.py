#!/usr/bin/env python
"""run_all.py - reproduce every table, figure and report in this package.

Usage
-----
    python run_all.py                 # run the whole pipeline in place
    FFR_DATA=/path/to/input.csv \
    FFR_OUT=/path/to/output python run_all.py

Runs 01_axis.py -> 02_motifs.py -> 03_figures.py -> 04_reports.py ->
05_methods.py in order.  Each stage reads only files written by the stages
before it, so the order is required.  Total runtime is about two minutes on a
2024 laptop; the permutation tests with leave-one-animal-out dominate it.

NUMBA_CACHE_DIR is set before scanpy is imported anywhere: on a read-only or
unusual install prefix, numba's cache locator otherwise raises
"RuntimeError: cannot cache function ...: no locator available".
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["01_axis.py", "02_motifs.py", "03_figures.py", "04_reports.py",
          "05_methods.py", "06_methods_pseudotime.py"]


def main():
    env = dict(os.environ)
    env.setdefault("NUMBA_CACHE_DIR", os.path.join(HERE, ".numba_cache"))
    os.makedirs(env["NUMBA_CACHE_DIR"], exist_ok=True)
    env.setdefault("PYTHONHASHSEED", "0")
    for s in STAGES:
        t0 = time.time()
        print(f"\n=== {s} " + "=" * (60 - len(s)), flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, s)], env=env,
                           cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"{s} failed with exit code {r.returncode}")
        print(f"--- {s} finished in {time.time() - t0:.1f} s", flush=True)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
