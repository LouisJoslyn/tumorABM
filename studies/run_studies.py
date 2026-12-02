"""Run the sensitivity analysis and the virtual cohort trial (metrics-only runs, resumable).

Usage (from tumor_abm/):
  .venv/bin/python studies/run_studies.py --lhs 400 --cohort 200 [--workers 14]
Outputs: studies/out/lhs/{samples.csv, runs/}  studies/out/cohort/{patients.json, runs/}
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, run_jobs  # noqa: E402
from designs import COHORT_TREAT_DAY, LHS_PARAMS, cohort_patients, lhs_samples  # noqa: E402

OUT = os.path.join(ROOT, "studies", "out")


def lhs_jobs(n):
    d = os.path.join(OUT, "lhs")
    os.makedirs(d, exist_ok=True)
    X = lhs_samples(n)
    names = [p[0] for p in LHS_PARAMS]
    with open(os.path.join(d, "samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "seed"] + names)
        for i, row in enumerate(X):
            w.writerow([f"lhs{i:04d}", 1000 + i] + [f"{v:.6g}" for v in row])
    jobs = []
    for i, row in enumerate(X):
        ov = {k: float(v) for k, v in zip(names, row) if k != "dummy"}
        jobs.append({"config": "config/default.yaml", "seed": 1000 + i, "name": f"lhs{i:04d}",
                     "out_root": os.path.join(d, "runs"), "overrides": ov})
    return jobs


def cohort_jobs(n):
    d = os.path.join(OUT, "cohort")
    os.makedirs(d, exist_ok=True)
    pts = cohort_patients(n)
    with open(os.path.join(d, "patients.json"), "w") as f:
        json.dump({"treat_day": COHORT_TREAT_DAY, "patients": pts}, f, indent=1)
    jobs = []
    for i, p in enumerate(pts):
        ov = {k: v for k, v in p.items() if "." in k}
        for arm, extra in [("ctl", {}), ("rx", {"treatment.day": float(COHORT_TREAT_DAY)})]:
            # same seed in both arms: identical until treatment starts (common random numbers)
            jobs.append({"config": "config/default.yaml", "seed": 5000 + i, "name": f"p{i:03d}_{arm}",
                         "out_root": os.path.join(d, "runs"), "overrides": {**ov, **extra}})
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lhs", type=int, default=0)
    ap.add_argument("--cohort", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    jobs = (lhs_jobs(a.lhs) if a.lhs else []) + (cohort_jobs(a.cohort) if a.cohort else [])
    run_jobs(jobs, workers=a.workers, log=lambda s: print(s, flush=True))
    print("STUDIES_DONE", flush=True)
