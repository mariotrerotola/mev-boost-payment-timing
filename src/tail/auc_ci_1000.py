"""AUC-PR difference (H+C+T minus H+T, delta 0) with 1000 replications, as stated in the text (tail_ci.py used 300).
python src/tail/auc_ci_1000.py -> results/noP/robust/auc_ci_1000.csv"""
import os, sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from tail_ci import auc_diff_ci, ROOT, SPD, TRAIN_D, STEP_D, SEQ_LEN
y_all = np.log(pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["value_eth"]).value_eth.values)
def one(k):
    P = pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet").sort_values("slot")
    tr = np.arange(k * STEP_D * SPD, (k * STEP_D + TRAIN_D) * SPD); tr = tr[(tr >= SEQ_LEN + 1) & ~np.isnan(y_all[tr])]
    lab = P.y.values > np.quantile(y_all[tr], 0.95)
    lo, hi = auc_diff_ci(lab, P["G_H+C+P+T"].values, P["G_H+P+T"].values, reps=1000)
    return dict(fold=k, d_auc_lo=lo, d_auc_hi=hi)
R = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(k) for k in range(4))); R.to_csv(f"{ROOT}/results/noP/robust/auc_ci_1000.csv", index=False); print(R)
