#!/bin/bash
# PH12: downstream analyses without P, after `run_experiments.py --noP` has written results/noP/d*.
cd "$(dirname "$0")/../.."; S=2025-12-01; E=2026-11-30; L=logs
python3 src/tail/tail_metrics.py --noP > $L/noP_tail_metrics.log 2>&1 &
python3 src/tail/tail_ci.py 0 --noP > $L/noP_tail_ci.log 2>&1 &
python3 src/bids/bids_check.py --noP > $L/noP_bids.log 2>&1 &
python3 src/tail/quantile_tail.py $S $E --noP --deltas=0 --jobs=4 > $L/noP_quantile_tail.log 2>&1 &
python3 src/robustness/lag2_check.py $S $E --noP --deltas=0 --jobs=4 > $L/noP_lag2.log 2>&1 &
wait; echo "light analyses done $(date)"
python3 src/robustness/robustness.py $S $E --noP --deltas=0 --folds=0,1 --jobs=3 > $L/noP_robust_d0.log 2>&1 &
python3 src/robustness/robustness.py $S $E --noP --deltas=0 --folds=2,3 --jobs=3 > $L/noP_robust_d0_f23.log 2>&1 &
python3 src/robustness/robustness.py $S $E --noP --deltas=12 --jobs=3 > $L/noP_robust_d12.log 2>&1 &
python3 src/robustness/robustness.py $S $E --noP --deltas=60 --jobs=3 > $L/noP_robust_d60.log 2>&1 &
wait; echo "robustness done $(date)"
python3 - <<'PY'
import pandas as pd, shutil, glob, os
b = "results/noP/robust"
m = pd.concat([pd.read_csv(f"{b}/d0_f0-1/metrics.csv"), pd.read_csv(f"{b}/d0_f2-3/metrics.csv")])
os.makedirs(f"{b}/d0/preds", exist_ok=True); m.to_csv(f"{b}/d0/metrics.csv", index=False)
for f in glob.glob(f"{b}/d0_f*/preds/*.npy"): shutil.copy(f, f"{b}/d0/preds/")
PY
python3 src/robustness/robust_summary.py --noP > $L/noP_robust_summary.log 2>&1; echo "all done $(date)"
