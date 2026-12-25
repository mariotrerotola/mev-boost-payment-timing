"""Descriptive check (2026-12-22): rule R2 (DM p < 0.05 in >= 3 of 4 folds) for the GRU against LightGBM H+C+T,
for the main training and for each of the three repeated trainings of PH2. Reads saved predictions, writes nothing.
python src/architecture/gru_seed_rule.py"""
import os, sys, numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import diebold_mariano
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/noP"
for d in (0, 12, 60):
    win = {}
    for k in range(4):
        p = pd.read_parquet(f"{R}/d{d}/preds/fold{k}_d{d}.parquet"); y = p.y.values
        assert np.allclose(y, np.load(f"{R}/robust/d{d}/preds/fold{k}_y.npy"))
        el = np.abs(p["G_H+C+P+T"].values - y)          # P is empty in results/noP
        runs = {"main": p["N2_GRU_H+C+P+T"].values} | {f"s{s}": np.load(f"{R}/robust/d{d}/preds/fold{k}_N2_GRU_s{s}.npy") for s in range(3)}
        for n, q in runs.items():
            e = np.abs(q - y); pv = diebold_mariano(e, el)[1]
            win.setdefault(n, []).append((100 * (1 - e.mean() / el.mean()), pv))
    for n, w in win.items():
        c = sum(g > 0 and pv < 0.05 for g, pv in w)
        print(f"delta {d:2d} {n:4s} " + " ".join(f"{g:+.2f}% (p={pv:.3f})" for g, pv in w) + f" -> {c}/4 {'superior' if c >= 3 else 'not superior'}")
