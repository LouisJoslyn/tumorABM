"""Shared helpers for parameter studies: parallel metrics-only runs and loading their results."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Study runs record metrics every 2 h (20 steps) and skip snapshots.
STUDY_RUN = {"run.frame_every": 20}


def _one(job):
    from model.sim import run
    t0 = time.time()
    run(os.path.join(ROOT, job["config"]), seed=job["seed"], name=job["name"], out_root=job["out_root"],
        overrides={**STUDY_RUN, **job["overrides"]}, verbose=False, save_snapshots=False)
    return job["name"], time.time() - t0


def run_jobs(jobs, workers=14, log=print):
    """Run jobs in parallel; skips any run whose timeseries.json already exists (resumable)."""
    todo = [j for j in jobs if not os.path.exists(os.path.join(j["out_root"], j["name"], "timeseries.json"))]
    log(f"{len(jobs) - len(todo)} done already, {len(todo)} to run on {workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            name, dt = f.result()
            el = time.time() - t0
            log(f"[{k}/{len(todo)}] {name} {dt:.0f}s  elapsed {el / 60:.1f} min  eta {el / k * (len(todo) - k) / 60:.1f} min")


def load_series(out_root, name):
    with open(os.path.join(out_root, name, "timeseries.json")) as f:
        return json.load(f)["series"]


def at_day(series, key, day):
    """Value of a series at the frame nearest a given day."""
    days = series["day"]
    i = min(range(len(days)), key=lambda k: abs(days[k] - day))
    return series[key][i]
