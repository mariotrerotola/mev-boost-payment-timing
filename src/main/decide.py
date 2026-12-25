"""Apply the preregistered decision rules R1-R3 (PREREGISTRATION.md) to results/d*/comparisons.csv.
python src/main/decide.py  -> prints verdicts and writes results/decisions.md and results/summary_*.csv
"""
import glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
comps = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/d*/comparisons.csv")], ignore_index=True)
mets = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RES}/d*/metrics.csv")], ignore_index=True)
FORECAST = (0, 12, 60)
lines = ["# Esito delle regole preregistrate\n"]

# R1: C improves at delta iff rel. MAE reduction >= 2% and bootstrap CI of (e_C - e_noC) lies below 0 in >= 3/4 folds
r1_any = False
for d in FORECAST:
    c = comps[(comps.delta == d) & (comps.model == "G_H+C+P+T") & (comps.ref == "G_H+P+T")].sort_values("fold")
    ok = (c.rel_reduction >= 0.02) & (c.diff_ci_hi < 0)
    verdict = ok.sum() >= 3 and len(c) == 4
    r1_any |= verdict
    lines.append(f"- R1 Δ={d}: folds passing {int(ok.sum())}/{len(c)}; rel. reduction per fold "
                 f"{', '.join(f'{x:.3f}' for x in c.rel_reduction)} -> **{'C migliora' if verdict else 'nessun miglioramento misurabile'}**")

# R2: best NN (among those compared with G) beats G[H+C+P+T] with DM p < 0.05 and lower loss in >= 3/4 folds
for d in FORECAST:
    cand = ["N1_MLP_H+C+P+T", "N2_GRU_H+C+P+T"]
    m = mets[(mets.delta == d) & mets.model.isin(cand)]
    best = m.groupby("model").mae.mean().idxmin()
    c = comps[(comps.delta == d) & (comps.model == best) & (comps.ref == "G_H+C+P+T")].sort_values("fold")
    ok = (c.dm_p < 0.05) & (c.dm_stat < 0)
    worse = (c.dm_p < 0.05) & (c.dm_stat > 0)
    verdict = ok.sum() >= 3 and len(c) == 4
    lines.append(f"- R2 Δ={d}: best NN = {best}; folds significantly better {int(ok.sum())}/{len(c)}, "
                 f"significantly worse {int(worse.sum())}/{len(c)}; rel. reduction per fold "
                 f"{', '.join(f'{x:.3f}' for x in c.rel_reduction)} -> **{'NN superiore' if verdict else 'NN non superiore'}**")

lines.append(f"- R3: {'non scatta (almeno un Δ con miglioramento da C)' if r1_any else 'SCATTA: articolo come misura di imprevedibilità ex-ante'}")

summ = (mets[mets.mae.notna()].groupby(["delta", "model"]).agg(mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
                                                                 auc_pr=("auc_pr", "mean"), base_rate=("base_rate", "mean"))
        .reset_index())
b1 = summ[summ.model == "B1_med32"].set_index("delta").mae_mean
summ["skill_vs_B1"] = 1 - summ.mae_mean / summ.delta.map(b1)
summ.to_csv(f"{RES}/summary_metrics.csv", index=False)
q = mets[mets.model.str.startswith("Gq")].groupby(["delta", "model"])[["pinball", "coverage"]].mean().reset_index()
q.to_csv(f"{RES}/summary_quantiles.csv", index=False)
open(f"{RES}/decisions.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(summ.pivot(index="model", columns="delta", values="mae_mean").round(4).to_string())
print(summ.pivot(index="model", columns="delta", values="skill_vs_B1").round(4).to_string())
print(q.round(4).to_string())
