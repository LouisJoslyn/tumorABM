"""Sampling designs for the two studies.

1. Global sensitivity analysis: Latin hypercube sample over uncertain parameters, untreated (Marino et al. 2008 LHS-PRCC,
   with a dummy parameter as the null reference).
2. Virtual cohort: patients spread along a cold-to-hot inflammation axis, each simulated untreated and with anti-PD-1.
"""
import numpy as np
from scipy.stats import qmc

# (section.key, low, high, log-uniform?)  "dummy" has no effect on the model.
LHS_PARAMS = [
    ("init.antigen0", 0.2, 1.0, False),
    ("init.pdl1_0", 0.05, 0.7, False),
    ("params.chemo_secrete", 0.25, 3.0, True),
    ("params.supp_secrete", 0.05, 0.8, True),
    ("params.k_kill", 0.02, 0.06, False),
    ("params.t_prime", 120.0, 264.0, False),
    ("params.r_recruit", 0.04, 0.16, True),
    ("params.T_div", 14.0, 24.0, False),
    ("params.mu", 0.001, 0.01, True),
    ("params.mut_sd", 0.05, 0.2, False),
    ("params.e_pdl1", 0.01, 0.04, False),
    ("params.e_chronic", 0.002, 0.008, False),
    ("params.pdl1_ifn", 0.1, 0.5, False),
    ("params.k_to_m2", 0.03, 0.12, True),
    ("params.k_to_m1", 0.075, 0.3, True),
    ("params.m2_supp", 1.0, 4.0, True),
    ("dummy", 0.0, 1.0, False),
]

LABELS = {
    "init.antigen0": "Antigenicity (founder)", "init.pdl1_0": "PD-L1 (founder)",
    "params.chemo_secrete": "Chemokine secretion", "params.supp_secrete": "Suppressor secretion",
    "params.k_kill": "T-cell kill strength", "params.t_prime": "Priming delay",
    "params.r_recruit": "T-cell recruitment rate", "params.T_div": "Tumor cell cycle time",
    "params.mu": "Mutation probability", "params.mut_sd": "Mutation step size",
    "params.e_pdl1": "PD-L1-driven exhaustion", "params.e_chronic": "Chronic exhaustion",
    "params.pdl1_ifn": "IFN-γ-induced PD-L1", "params.k_to_m2": "Macrophage → M2 rate",
    "params.k_to_m1": "Macrophage → M1 rate", "params.m2_supp": "M2 suppressor output", "dummy": "Dummy (no effect)",
}


def lhs_samples(n, seed=2026):
    u = qmc.LatinHypercube(d=len(LHS_PARAMS), seed=seed).random(n)
    out = np.empty_like(u)
    for j, (_, lo, hi, log) in enumerate(LHS_PARAMS):
        out[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo))) if log else lo + u[:, j] * (hi - lo)
    return out


# Virtual cohort: each trait interpolates between a "cold" and a "hot" value along a latent inflammation score,
# with per-trait noise so patients with the same score still differ. PD-L1 and growth rate vary independently.
COHORT_AXIS = [  # (section.key, cold, hot, log scale?)
    ("init.antigen0", 0.3, 0.95, False),
    ("params.chemo_secrete", 0.25, 3.0, True),
    ("params.supp_secrete", 0.7, 0.08, True),
    ("params.t_prime", 240.0, 168.0, False),
]
COHORT_INDEP = [  # (section.key, low, high, log?)
    ("init.pdl1_0", 0.1, 0.7, False),
    ("params.T_div", 15.0, 22.0, False),
    ("params.mu", 0.001, 0.008, True),
]
COHORT_TREAT_DAY = 14


def cohort_patients(n, seed=7, noise=0.15):
    rng = np.random.default_rng(seed)
    pts = []
    for i in range(n):
        z = rng.random()  # latent inflammation, 0 = cold, 1 = hot
        p = {"inflammation": round(float(z), 4)}
        for key, cold, hot, log in COHORT_AXIS:
            w = float(np.clip(z + rng.normal(0, noise), 0, 1))
            p[key] = float(np.exp(np.log(cold) + w * (np.log(hot) - np.log(cold)))) if log else cold + w * (hot - cold)
        for key, lo, hi, log in COHORT_INDEP:
            u = rng.random()
            p[key] = float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))) if log else lo + u * (hi - lo)
        pts.append(p)
    return pts
