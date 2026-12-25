"""Point 2 of the 2026-12-22 review: December gain (PH19 phase B) with the 8 days used to set the criteria left out of the
second-stage calibration. python src/exchange/ph19_dec_excl8.py -> results/noP/robust/ph19/dec_excl8.csv"""
import os, glob, datetime as dt, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; O = f"{R}/ph19"
SEEN = {dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")}
P = pd.concat([pd.read_parquet(f).assign(phase=os.path.basename(f)[6]) for f in sorted(glob.glob(f"{O}/preds_[AB]_fold*.parquet"))]).set_index("slot")
B = pd.concat([pd.read_parquet(f, columns=["best_0"]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
D = P.join(B, how="inner"); D = D[D.best_0 > 0]; D = D[D.groupby("day").y.transform("size") > 1000].copy(); D["lb"] = np.log(D.best_0)
C = ["HT", "V", "V+A", "V+R", "C"]; dec = sorted(D[D.phase == "B"].day.unique()); assert len(dec) == 20 and len(SEEN) == 8
def day(d, excl):
    Q = D[D.day < d]; Q = Q[~Q.day.isin(SEEN)] if excl else Q
    trn = Q.sample(20000, random_state=0); tst = D[D.day == d]
    return pd.DataFrame({c: np.abs(QuantileRegressor(quantile=0.5, alpha=0, solver="highs").fit(trn[["lb", c]].values, trn.y).predict(tst[["lb", c]].values) - tst.y.values) for c in C}).assign(day=d)
rows = []
for excl in (False, True):
    E = pd.concat(Parallel(n_jobs=8)(delayed(day)(d, excl) for d in dec)); S = E.groupby("day")[C].sum(); rng = np.random.default_rng(0)
    I = [rng.integers(0, 20, 20) for _ in range(1000)]
    for c in C[1:]:
        g = lambda s: 1 - s[c].sum() / s["HT"].sum(); b = [g(S.iloc[i]) for i in I]
        rows.append(dict(esclusi8=excl, conf=c, gain=g(S), lo=np.quantile(b, .025), hi=np.quantile(b, .975), n=len(E)))
T = pd.DataFrame(rows); T.to_csv(f"{O}/dec_excl8.csv", index=False); print(T.round(4).to_string())
