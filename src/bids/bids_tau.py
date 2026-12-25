"""PH15 V5: calibrated bid (LODO LAD) at tau = -2, -4, +2, -8, 0 s against the GRU on the same rows; 120 full test days.
python src/bids/bids_tau.py -> results/noP/robust/bids_tau.csv (appended one tau at a time)"""
import glob, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
TAUS = (-2, -4, 2, -8, 0); GRU = "N2_GRU_H+C+P+T"
B = pd.concat([pd.read_parquet(f, columns=[f"best_{t}" for t in TAUS]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet", columns=["slot", "y", GRU]).assign(fold=k) for k in range(4)]).set_index("slot")
D = P.join(B, how="inner"); D = D[D.groupby("day").y.transform("size") > 1000]
def fit(trn, tst, cols):
    trn = trn.sample(min(len(trn), 20000), random_state=0)
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[cols], trn.y)
    return pd.Series(np.abs(q.predict(tst[cols]) - tst.y.values), index=tst.index)
rows = []
for tau in TAUS:
    E = D[D[f"best_{tau}"].notna()][["day", "fold", "y", GRU]].copy(); E["lb"] = np.log(D.loc[E.index, f"best_{tau}"]); days = sorted(E.day.unique())
    for name, cols in {"bid": ["lb"], "bid+GRU": ["lb", GRU]}.items():
        X = E[["day", "y"] + cols]
        E["e_" + name] = pd.concat(Parallel(n_jobs=8)(delayed(fit)(X[X.day != d], X[X.day == d], cols) for d in days))
    E["e_GRU"] = (E[GRU] - E.y).abs()
    r = dict(tau=tau, coverage=len(E) / len(D), n=len(E), raw=(E.y - E.lb).abs().mean(), bid=E.e_bid.mean(), bid_GRU=E["e_bid+GRU"].mean(), GRU=E.e_GRU.mean())
    for k, F in E.groupby("fold"): r.update({f"bid_f{k}": F.e_bid.mean(), f"bidGRU_f{k}": F["e_bid+GRU"].mean(), f"GRU_f{k}": F.e_GRU.mean()})
    rows.append(r); pd.DataFrame(rows).to_csv(f"{R}/bids_tau.csv", index=False); print(pd.Series(r).round(4).to_dict(), flush=True)
