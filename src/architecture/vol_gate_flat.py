"""PH18 add-on: GRU vs G_flat (three-seed means) by volatility decile, delta 0."""
import os, numpy as np, pandas as pd
import os, sys; sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import block_bootstrap_ci
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); B = f"{ROOT}/results/noP/robust/d0/preds"
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start"]).set_index("slot")
z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr**2)])
for k in range(4):
    P = pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet", columns=["slot", "y"]); y = np.load(f"{B}/fold{k}_y.npy")
    assert len(y) == len(P) and np.allclose(y, P.y.values)
    cut = S.loc[P.slot, "t_start"].values.astype(np.int64) - t0; s = np.sqrt(c2[cut] - c2[cut - 60])
    top = s >= np.quantile(s, 0.9)
    eg = np.abs(np.mean([np.load(f"{B}/fold{k}_N2_GRU_s{i}.npy") for i in range(3)], 0) - y)
    ef = np.abs(np.mean([np.load(f"{B}/fold{k}_G_flat_s{i}.npy") for i in range(3)], 0) - y)
    eg1 = [np.abs(np.load(f"{B}/fold{k}_N2_GRU_s{i}.npy") - y)[top].mean() for i in range(3)]
    ef1 = [np.abs(np.load(f"{B}/fold{k}_G_flat_s{i}.npy") - y)[top].mean() for i in range(3)]
    lo, hi = block_bootstrap_ci(ef[top] - eg[top]); m = ef[top].mean()
    print(f"fold {k}: top decile red GRU vs G_flat (ens. of seeds) {(m - eg[top].mean())/m:.4f} CI [{lo/m:.4f},{hi/m:.4f}]; "
          f"seed MAE GRU {np.round(eg1,4)} flat {np.round(ef1,4)}; all slots {(ef.mean()-eg.mean())/ef.mean():.4f}")
