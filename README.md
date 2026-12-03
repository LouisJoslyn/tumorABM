# Tumor–Immune ABM

Stochastic 2D agent-based model of tumor growth and CD8 T-cell killing (Python + Numba).
The design is in [SPEC.md](SPEC.md).

![Dashboard walkthrough: single runs, lineage view, chart seeking, and side-by-side treatment comparison](docs/dashboard_demo.gif)

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install --only-binary=:all: numba llvmlite
.venv/bin/pip install --prefer-binary numpy scipy zarr matplotlib pyyaml imageio imageio-ffmpeg
```

## Run a simulation
```bash
.venv/bin/python run.py config/hot.yaml --seed 1                  # -> runs/hot_s1/
.venv/bin/python run.py config/cold.yaml --seed 2 --days 30
.venv/bin/python run.py config/hot.yaml --name test --set params.k_kill=0.05 --set init.antigen0=0.6
.venv/bin/python run.py config/pdl1_high.yaml --treat 14                 # anti-PD-1 from day 14
./batch.sh runs "hot cold" "1 2 3"                                      # configs x seeds in parallel + summary
.venv/bin/python summarize.py runs                                      # one-line outcome per run
```

## Parameter studies
Metrics-only runs (no snapshots or videos), shown in the dashboard's **Studies** tab.
```bash
.venv/bin/python studies/run_studies.py --lhs 400 --cohort 200 --workers 14   # ~3 h on 14 cores, resumable
.venv/bin/python studies/analyze.py                                         # -> studies/out/results.json, dashboard/studies.js
```
* **Global sensitivity analysis**: Latin hypercube sample of 16 parameters plus a dummy parameter, untreated runs, partial rank
  correlation (PRCC) against tumor burden, T cells in the tumor, kills and M2 macrophages at days 10–40 (Marino et al. 2008).
* **Virtual anti-PD-1 trial**: patients drawn along a cold-to-hot inflammation axis with independent PD-L1, growth and mutation
  rates. Each patient runs untreated and treated from day 14 with the same seed. RECIST-like response at day 40,
  Kaplan–Meier time to progression with a log-rank test, and ROC AUC of day-14 features for predicting response.

Results from the committed run (400 LHS runs, 200 patients × 2 arms):
* Untreated tumor burden at day 40 is set mostly by the tumor cell cycle time (PRCC −0.88). Of the immune parameters, founder
  PD-L1 (+0.25) and T-cell recruitment (−0.23) matter most. Cumulative kills depend on founder PD-L1 (−0.84), chemokine
  secretion (+0.79) and antigenicity (+0.79). Mutation and chronic-exhaustion parameters are no stronger than the dummy.
* Anti-PD-1 gives a 23.5% response rate (43 CR, 4 PR), against 0% untreated. Log-rank p ≈ 6e-36. Response is concentrated
  in hot tumors: 73% in the hot third, 1% intermediate, 0% cold.
* At day 14, inflammation score, antigenicity, T cells per tumor cell and the exhausted fraction of T cells predict response
  (AUC 0.92–0.96), as does a low M2 fraction (AUC 0.07, i.e. 0.93 inverted). Tumor PD-L1 does not (AUC 0.48).

## Render
```bash
./render_all.sh                                                   # every video the dashboard uses
```
```bash
.venv/bin/python -m viz.render runs/hot_s1                        # video.mp4 + poster
.venv/bin/python -m viz.render runs/hot_s1 --mode lineage         # colour by clone
.venv/bin/python -m viz.render runs/hot_s1 --stills 10,20,30      # PNG checks
```

## Dashboard
```bash
.venv/bin/python dashboard/build.py
python3 dashboard/serve.py                                        # open http://localhost:8777 (supports video seeking)
```
(`dashboard/index.html` also opens directly from disk; the data is in `data.js`.)

## Demo GIF
`docs/dashboard_demo.gif` is recorded from the running dashboard with `dashboard/record_demo.py`
(needs `pip install playwright` and Google Chrome; start `serve.py` first):
```bash
python dashboard/record_demo.py /tmp/frames   # Chrome screencast frames + ffmpeg concat list
cd /tmp/frames && ffmpeg -f concat -i list.txt -t 34 -vf "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" demo.gif
```
