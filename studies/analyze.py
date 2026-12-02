"""Analyze the sensitivity study (LHS-PRCC) and the virtual cohort trial.

Usage: .venv/bin/python studies/analyze.py
Writes studies/out/results.json and dashboard/studies.js (window.ABM_STUDIES), and prints a summary.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, at_day, load_series  # noqa: E402
from designs import LABELS, LHS_PARAMS  # noqa: E402

sys.path.insert(0, ROOT)
from model.outcome import classify  # noqa: E402

OUT = os.path.join(ROOT, "studies", "out")
DAYS = [10, 20, 30, 40]
OUTPUTS = {  # key -> (label, function of series at day)
    "tumor": ("Tumor burden (log10 live cells)", lambda s, d: math.log10(at_day(s, "tumor_live", d) + 1)),
    "t_in": ("Active T cells in tumor", lambda s, d: at_day(s, "t_in_tumor", d)),
    "kills": ("Cumulative kills (log10)", lambda s, d: math.log10(at_day(s, "kills_cum", d) + 1)),
    "m2": ("M2 macrophages", lambda s, d: at_day(s, "mac_m2", d)),
}


# ---------- PRCC ----------
def prcc(X, y):
    """Partial rank correlation of each column of X with y, controlling for the other columns."""
    n, k = X.shape
    R = np.column_stack([stats.rankdata(X[:, j]) for j in range(k)])
    ry = stats.rankdata(y)
    out = []
    for j in range(k):
        Z = np.column_stack([np.ones(n), np.delete(R, j, axis=1)])
        rx = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        rr = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        r = float(np.corrcoef(rx, rr)[0, 1]) if rx.std() > 0 and rr.std() > 0 else 0.0
        df = n - 2 - (k - 1)
        t = r * math.sqrt(df / max(1e-12, 1 - r * r))
        p = float(2 * stats.t.sf(abs(t), df))
        out.append((r, p))
    return out


def analyze_lhs():
    d = os.path.join(OUT, "lhs")
    with open(os.path.join(d, "samples.csv")) as f:
        rows = list(csv.DictReader(f))
    names = [p[0] for p in LHS_PARAMS]
    X, series, keep = [], [], []
    for r in rows:
        try:
            s = load_series(os.path.join(d, "runs"), r["run"])
        except FileNotFoundError:
            continue
        X.append([float(r[k]) for k in names])
        series.append(s)
        keep.append(r["run"])
    X = np.array(X)
    n = len(keep)
    res = {"n": n, "params": [{"key": k, "label": LABELS[k], "lo": lo, "hi": hi, "log": lg}
                              for k, lo, hi, lg in LHS_PARAMS],
           "days": DAYS, "outputs": {k: v[0] for k, v in OUTPUTS.items()}, "prcc": {}}
    for ok, (_, fn) in OUTPUTS.items():
        res["prcc"][ok] = {}
        for day in DAYS:
            y = np.array([fn(s, day) for s in series], float)
            res["prcc"][ok][str(day)] = [{"r": round(r, 4), "p": p} for r, p in prcc(X, y)]
    # also PRCC over a finer time grid for tumor burden (for the time-course chart)
    fine = list(range(8, 41, 2))
    res["tumor_time"] = {"days": fine, "r": [[round(r, 4) for r, _ in
                                              prcc(X, np.array([OUTPUTS["tumor"][1](s, dd) for s in series]))]
                                             for dd in fine]}
    outc = [classify(s["tumor_live"]) for s in series]
    res["outcomes"] = {o: outc.count(o) for o in ["elimination", "residual", "equilibrium", "escape"]}
    # per-run points for a 2-parameter outcome map
    res["points"] = [{"x": {k: round(float(v), 5) for k, v in zip(names, x)}, "outcome": o,
                      "final": s["tumor_live"][-1]} for x, o, s in zip(X, outc, series)]
    return res


# ---------- virtual cohort ----------
def response_cat(base, end):
    """RECIST-like category from 2D equivalent diameter (sqrt of live cell count)."""
    if end == 0:
        return "CR"
    r = math.sqrt(end) / math.sqrt(base)
    if r <= 0.7:
        return "PR"
    if r >= 1.2:
        return "PD"
    return "SD"


def progression_time(s, t0, floor=200):
    """Days after t0 until diameter >= 1.2 x its nadir since t0 (and >= floor cells). None = censored."""
    days, cells = s["day"], s["tumor_live"]
    nadir = None
    for d, c in zip(days, cells):
        if d < t0:
            continue
        dd = math.sqrt(c)
        nadir = dd if nadir is None else min(nadir, dd)
        if c >= floor and dd >= 1.2 * nadir and d > t0:
            return round(d - t0, 3)
    return None


def km(times, horizon):
    """Kaplan-Meier curve as step points [(t, S)] for event times (None = censored at horizon)."""
    ev = sorted(t for t in times if t is not None)
    n_risk, S, pts = len(times), 1.0, [(0.0, 1.0)]
    i = 0
    while i < len(ev):
        t = ev[i]
        d = sum(1 for x in ev if x == t)
        S *= 1 - d / n_risk
        pts.append((t, round(S, 4)))
        n_risk -= d
        i += d
    pts.append((horizon, round(S, 4)))
    return pts


def logrank(a, b):
    """Two-group log-rank test; event times with None = censored at end."""
    ta = sorted(t for t in a if t is not None)
    tb = sorted(t for t in b if t is not None)
    times = sorted(set(ta + tb))
    na, nb = len(a), len(b)
    O_E, V = 0.0, 0.0
    for t in times:
        da, db = ta.count(t), tb.count(t)
        d, n = da + db, na + nb
        if n < 2:
            break
        e = d * na / n
        O_E += da - e
        V += d * (na / n) * (nb / n) * (n - d) / max(1, n - 1)
        na -= da
        nb -= db
    chi2 = O_E ** 2 / V if V > 0 else 0.0
    return chi2, float(stats.chi2.sf(chi2, 1))


def auc(pos, neg):
    if not pos or not neg:
        return None
    u = stats.mannwhitneyu(pos, neg).statistic
    return float(u / (len(pos) * len(neg)))


def analyze_cohort():
    d = os.path.join(OUT, "cohort")
    with open(os.path.join(d, "patients.json")) as f:
        meta = json.load(f)
    t0 = meta["treat_day"]
    rd = os.path.join(d, "runs")
    pts = []
    for i, p in enumerate(meta["patients"]):
        try:
            sc, sr = load_series(rd, f"p{i:03d}_ctl"), load_series(rd, f"p{i:03d}_rx")
        except FileNotFoundError:
            continue
        base = at_day(sr, "tumor_live", t0)
        row = {"id": i, "inflammation": p["inflammation"], "params": {k: v for k, v in p.items() if "." in k},
               "base": base, "end_ctl": sc["tumor_live"][-1], "end_rx": sr["tumor_live"][-1]}
        if base == 0:
            row["evaluable"] = False
        else:
            row["evaluable"] = True
            row["resp_rx"] = response_cat(base, row["end_rx"])
            row["resp_ctl"] = response_cat(base, row["end_ctl"])
            row["dchange_rx"] = round(100 * (math.sqrt(row["end_rx"]) / math.sqrt(base) - 1), 1)
            row["dchange_ctl"] = round(100 * (math.sqrt(row["end_ctl"]) / math.sqrt(base) - 1), 1)
            row["prog_rx"] = progression_time(sr, t0)
            row["prog_ctl"] = progression_time(sc, t0)
            nl = max(1, base)
            mt = at_day(sr, "mac_total", t0) or 0
            row["bio"] = {
                "t_density": round(1000 * at_day(sr, "t_in_tumor", t0) / nl, 3),
                "t_exhausted_frac": round(at_day(sr, "t_exhausted", t0) /
                                          max(1, at_day(sr, "t_exhausted", t0) + at_day(sr, "t_active", t0)), 4),
                "pdl1_eff": at_day(sr, "pdl1_eff_mean", t0),
                "antigen": at_day(sr, "antigen_mean", t0),
                "m2_frac": round(at_day(sr, "mac_m2", t0) / mt, 4) if mt else 0.0,
                "tumor_size": base,
                "clones": at_day(sr, "n_lineages", t0),
            }
        pts.append(row)
    ev = [p for p in pts if p["evaluable"]]
    horizon = 40 - t0
    cats = ["CR", "PR", "SD", "PD"]
    res = {"n": len(pts), "n_evaluable": len(ev), "n_cleared_before_rx": len(pts) - len(ev), "treat_day": t0,
           "response": {arm: {c: sum(1 for p in ev if p[f"resp_{arm}"] == c) for c in cats} for arm in ["rx", "ctl"]}}
    for arm in ["rx", "ctl"]:
        r = res["response"][arm]
        res["response"][arm]["ORR"] = round((r["CR"] + r["PR"]) / max(1, len(ev)), 4)
    a, b = [p["prog_rx"] for p in ev], [p["prog_ctl"] for p in ev]
    chi2, pval = logrank(a, b)
    res["km"] = {"rx": km(a, horizon), "ctl": km(b, horizon), "logrank_chi2": round(chi2, 2), "logrank_p": pval,
                 "horizon": horizon,
                 "events": {"rx": sum(t is not None for t in a), "ctl": sum(t is not None for t in b)}}
    # response by inflammation tertile
    tert = []
    for lo, hi, lbl in [(0, 1 / 3, "Cold"), (1 / 3, 2 / 3, "Intermediate"), (2 / 3, 1.01, "Hot")]:
        g = [p for p in ev if lo <= p["inflammation"] < hi]
        tert.append({"label": lbl, "n": len(g), **{c: sum(1 for p in g if p["resp_rx"] == c) for c in cats},
                     "ctl_ORR": round(sum(p["resp_ctl"] in ("CR", "PR") for p in g) / max(1, len(g)), 3)})
    res["by_inflammation"] = tert
    # biomarkers at day 14 (pre-treatment) vs objective response on treatment
    labels = {"t_density": "T cells in tumor per 1,000 tumor cells", "t_exhausted_frac": "Exhausted fraction of T cells",
              "pdl1_eff": "Mean effective PD-L1", "antigen": "Mean antigenicity",
              "m2_frac": "M2 fraction of macrophages", "tumor_size": "Tumor size (live cells)",
              "clones": "Number of clones", "inflammation": "Latent inflammation score"}
    rng = np.random.default_rng(0)
    bios = []
    for k, lbl in labels.items():
        vals = [(p["inflammation"] if k == "inflammation" else p["bio"][k]) for p in ev]
        resp = [p["resp_rx"] in ("CR", "PR") for p in ev]
        ok = [(v, r) for v, r in zip(vals, resp) if v is not None]
        pos = [v for v, r in ok if r]
        neg = [v for v, r in ok if not r]
        A = auc(pos, neg)
        boots = []
        for _ in range(500):
            idx = rng.integers(0, len(ok), len(ok))
            bp = [ok[j][0] for j in idx if ok[j][1]]
            bn = [ok[j][0] for j in idx if not ok[j][1]]
            if bp and bn:
                boots.append(auc(bp, bn))
        ci = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)] if boots else None
        bios.append({"key": k, "label": lbl, "auc": round(A, 3) if A is not None else None, "ci": ci,
                     "median_resp": float(np.median(pos)) if pos else None,
                     "median_non": float(np.median(neg)) if neg else None})
    res["biomarkers"] = sorted(bios, key=lambda b: -abs((b["auc"] or 0.5) - 0.5))
    res["patients"] = [{k: p.get(k) for k in ["id", "inflammation", "base", "end_rx", "end_ctl", "evaluable", "resp_rx",
                                                "resp_ctl", "dchange_rx", "dchange_ctl", "prog_rx", "prog_ctl", "bio"]}
                       for p in pts]
    return res


def main():
    res = {}
    if os.path.exists(os.path.join(OUT, "lhs", "samples.csv")):
        res["lhs"] = analyze_lhs()
    if os.path.exists(os.path.join(OUT, "cohort", "patients.json")):
        res["cohort"] = analyze_cohort()
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f)
    with open(os.path.join(ROOT, "dashboard", "studies.js"), "w") as f:
        f.write("window.ABM_STUDIES = ")
        json.dump(res, f)
        f.write(";\n")
    if "lhs" in res:
        L = res["lhs"]
        print(f"LHS: n={L['n']} outcomes={L['outcomes']}")
        for ok in OUTPUTS:
            pr = L["prcc"][ok]["40"]
            dummy = abs(pr[-1]["r"])
            top = sorted(zip(LHS_PARAMS, pr), key=lambda z: -abs(z[1]["r"]))
            sig = [f"{LABELS[p[0]]} {v['r']:+.2f}" for p, v in top if v["p"] < 0.01 and abs(v["r"]) > dummy][:8]
            print(f"  day40 {ok}: dummy |r|={dummy:.2f}; " + "; ".join(sig))
    if "cohort" in res:
        C = res["cohort"]
        print(f"Cohort: n={C['n']} evaluable={C['n_evaluable']} (cleared before treatment {C['n_cleared_before_rx']})")
        print("  response rx :", C["response"]["rx"])
        print("  response ctl:", C["response"]["ctl"])
        print(f"  log-rank chi2={C['km']['logrank_chi2']} p={C['km']['logrank_p']:.2g} events={C['km']['events']}")
        for t in C["by_inflammation"]:
            print("  ", t)
        for b in C["biomarkers"]:
            print(f"   AUC {b['auc']} {b['ci']}  {b['label']}")


if __name__ == "__main__":
    main()
