"""Apply the PH2/PH5 rules written in PREREGISTRATION.md (12:40, before folds 1-3) to results/robust/d{delta}.
python src/robustness/robust_summary.py -> results/robust/summary.md, summary.csv
PH2: GRU beats G_flat at delta iff in >= 3/4 folds (i) seed-mean MAE lower, (ii) gap > 2 x max seed sd of the two,
     (iii) moving-block bootstrap CI of per-slot |e_GRU| - |e_flat| (seed 0 vs seed 0) excludes 0.
PH5: drop P iff G[H+C+T] is not worse than G[H+C+P+T] (seed mean) by more than 0.5% in >= 3/4 folds at every delta.
"""
import os, sys
import numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import block_bootstrap_ci

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
rows, lines = [], ["# PH2 / PH5 (post-hoc, regole scritte prima dei fold 1-3)\n"]
ph5_all = True
for d in (0, 12, 60):
    base = f"{RES}/robust/d{d}"
    m = pd.read_csv(f"{base}/metrics.csv")
    folds = [k for k, g in m.groupby("fold") if len(g) == 11]
    ph2_pass, ph5_pass = 0, 0
    for k in folds:
        g = m[m.fold == k]
        mu = g.groupby("model").mae.mean(); sd = g.groupby("model").mae.std()
        y = np.load(f"{base}/preds/fold{k}_y.npy")
        e_g = np.abs(np.load(f"{base}/preds/fold{k}_N2_GRU_s0.npy") - y)
        e_f = np.abs(np.load(f"{base}/preds/fold{k}_G_flat_s0.npy") - y)
        lo, hi = block_bootstrap_ci(e_g - e_f)
        gap = mu["G_flat"] - mu["N2_GRU"]; thr = 2 * max(sd["N2_GRU"], sd["G_flat"])
        ok2 = (gap > 0) and (gap > thr) and (hi < 0)
        rel_p = mu["G_H+C+T"] / mu["G_H+C+P+T"] - 1; ok5 = rel_p <= 0.005
        ph2_pass += ok2; ph5_pass += ok5
        rows.append(dict(delta=d, fold=k, G=mu["G_H+C+P+T"], G_noP=mu["G_H+C+T"], G_HT=mu["G_H+T"], G_flat=mu["G_flat"],
                         GRU=mu["N2_GRU"], sd_GRU=sd["N2_GRU"], sd_flat=sd["G_flat"], sd_G=sd["G_H+C+P+T"],
                         gru_vs_flat=mu["N2_GRU"] / mu["G_flat"] - 1, ci_lo=lo, ci_hi=hi, ph2_fold=ok2,
                         noP_vs_P=rel_p, ph5_fold=ok5))
    v2 = ph2_pass >= 3 and len(folds) == 4; v5 = ph5_pass >= 3 and len(folds) == 4
    ph5_all &= v5
    lines.append(f"- Δ={d} ({len(folds)} fold): PH2 fold superati {ph2_pass}/{len(folds)} -> "
                 f"**{'GRU superiore a parità di informazione' if v2 else 'nessun vantaggio architetturale robusto'}**; "
                 f"PH5 fold senza peggioramento >0.5% {ph5_pass}/{len(folds)}")
lines.append(f"- PH5 complessivo: **{'P si toglie' if ph5_all else 'P resta'}**")
R = pd.DataFrame(rows); R.to_csv(f"{RES}/robust/summary.csv", index=False)
txt = "\n".join(lines) + "\n\n" + R.round(4).to_string(index=False) + "\n"
open(f"{RES}/robust/summary.md", "w").write(txt); print(txt)
