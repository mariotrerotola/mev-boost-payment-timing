"""PH17: forward (expanding-window) calibration of the bid at tau=-4,-2 s vs GRU at delta 12 and 0, same rows, by fold."""
import glob, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
TAUS = (-4, -2); GRU = "N2_GRU_H+C+P+T"
B = pd.concat([pd.read_parquet(f, columns=[f"best_{t}" for t in TAUS]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
def preds(d): return pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d{d}/preds/fold{k}_d{d}.parquet", columns=["slot", "y", GRU]).assign(fold=k) for k in range(4)]).set_index("slot")
P0 = preds(0); P12 = preds(12)[[GRU]].rename(columns={GRU: "g12"})
D = P0.join(P12, how="inner").join(B, how="inner"); D = D[D.groupby("day").y.transform("size") > 1000]
def fit(trn, tst):
    trn = trn.sample(min(len(trn), 20000), random_state=0)
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[["lb"]], trn.y)
    return pd.Series(np.abs(q.predict(tst[["lb"]]) - tst.y.values), index=tst.index)
rows = []
for tau in TAUS:
    E = D[D[f"best_{tau}"].notna()][["day", "fold", "y", GRU, "g12"]].copy(); E["lb"] = np.log(D.loc[E.index, f"best_{tau}"])
    days = sorted(E.day.unique())
    e = pd.concat(Parallel(n_jobs=8)(delayed(fit)(E[E.day < d], E[E.day == d]) for d in days[1:]))
    E = E.loc[e.index]; E["e_bid"] = e; E["e0"] = (E[GRU] - E.y).abs(); E["e12"] = (E.g12 - E.y).abs()
    r = dict(tau=tau, n=len(E), bid=E.e_bid.mean(), GRU0=E.e0.mean(), GRU12=E.e12.mean())
    for k, F in E.groupby("fold"): r.update({f"bid_f{k}": F.e_bid.mean(), f"GRU12_f{k}": F.e12.mean(), f"GRU0_f{k}": F.e0.mean()})
    rows.append(r); print(pd.Series(r).round(4).to_dict(), flush=True)
pd.DataFrame(rows).to_csv(f"{R}/bids_tau_fwd.csv", index=False)
