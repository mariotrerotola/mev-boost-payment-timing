"""Post-hoc PH7: moving-block bootstrap intervals for the value-weighted and tail results at a given delta.

python src/tail/tail_ci.py [delta=0] -> results/robust/tail_ci_d{delta}.csv
Per fold, for the pairs (with C vs without C) and (with C vs rolling median):
  - difference in MAE measured in ETH, exp(forecast) against the payment;
  - difference in mean absolute log error on the top 5% of test blocks by realised value;
  - difference in AUC-PR for the pre-specified high-value indicator (y above the 95th percentile of training y).
Blocks of 300 slots as in the main run; 1000 replications (300 for AUC-PR).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import block_bootstrap_ci

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
SPD, TRAIN_D, VAL_D, TEST_D, STEP_D, SEQ_LEN = 7200, 90, 14, 30, 60, 64
PAIRS = [("G_H+C+P+T", "G_H+P+T"), ("G_H+C+P+T", "B1_med32")]


def auc_diff_ci(lab, a, b, block=300, reps=300, seed=0):
    n = len(lab); nb = int(np.ceil(n / block)); rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        idx = (rng.integers(0, n - block + 1, size=nb)[:, None] + np.arange(block)[None, :]).ravel()[:n]
        if lab[idx].sum() == 0: continue
        out.append(average_precision_score(lab[idx], a[idx]) - average_precision_score(lab[idx], b[idx]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main(delta):
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth"])
    y_all = np.log(slots.value_eth.values); L0 = 1 + max(delta, 0) // 12
    rows = []
    for k in range(4):
        P = pd.read_parquet(f"{RES}/d{delta}/preds/fold{k}_d{delta}.parquet").sort_values("slot")
        tr = np.arange(k * STEP_D * SPD, (k * STEP_D + TRAIN_D) * SPD)
        tr = tr[(tr >= SEQ_LEN + L0) & ~np.isnan(y_all[tr])]
        thr = np.quantile(y_all[tr], 0.95)
        y = P.y.values; v = np.exp(y); lab = y > thr; top = v >= np.quantile(v, 0.95)
        for m, ref in PAIRS:
            pm, pr = P[m].values, P[ref].values
            d_eth = np.abs(np.exp(pm) - v) - np.abs(np.exp(pr) - v)
            d_tail = (np.abs(pm - y) - np.abs(pr - y))[top]
            lo, hi = block_bootstrap_ci(d_eth); tlo, thi = block_bootstrap_ci(d_tail, block=30)
            alo, ahi = auc_diff_ci(lab, pm, pr)
            rows.append(dict(delta=delta, fold=k, model=m, ref=ref, base_rate=lab.mean(),
                             mae_eth=np.abs(np.exp(pm) - v).mean(), mae_eth_ref=np.abs(np.exp(pr) - v).mean(),
                             d_eth=d_eth.mean(), d_eth_lo=lo, d_eth_hi=hi,
                             tail_log=np.abs(pm - y)[top].mean(), tail_log_ref=np.abs(pr - y)[top].mean(),
                             d_tail=d_tail.mean(), d_tail_lo=tlo, d_tail_hi=thi,
                             auc=average_precision_score(lab, pm), auc_ref=average_precision_score(lab, pr),
                             d_auc_lo=alo, d_auc_hi=ahi))
    R = pd.DataFrame(rows); R.to_csv(f"{RES}/robust/tail_ci_d{delta}.csv", index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
