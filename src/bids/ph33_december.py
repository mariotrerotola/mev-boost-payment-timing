"""PH33 E: gain from exchange data given the highest bid on December 1-20, 2026, with the Ultra Sound bids in calibration and test. Same design as ph19_dec_excl8.py.
python src/bids/ph33_december.py -> results/noP/robust/ph33/december.csv"""
import os, sys, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]; from relayscan_us import ROOT, SEEN; from lad_fast import lad
R = f"{ROOT}/results/noP/robust"; dec = [f"2026-12-{k:02d}" for k in range(1, 21)]
P = pd.concat([pd.read_parquet(f).assign(phase=os.path.basename(f)[6]) for f in sorted(glob.glob(f"{R}/ph19/preds_[AB]_fold*.parquet"))]).set_index("slot")
B = pd.concat([pd.read_parquet(f, columns=["best_0"]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
D = P.join(B, how="inner"); D = D[D.day <= dec[-1]]; days = sorted(set(D.day) - set(SEEN))
U = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/bids_us/{d}.parquet", columns=["us_0"]) for d in days if os.path.exists(f"{ROOT}/data/proc/bids_us/{d}.parquet")]).groupby(level=0).max().us_0.reindex(D.index)
assert all(os.path.exists(f"{ROOT}/data/proc/bids_us/{d}.parquet") for d in dec)
D["old"] = D.best_0.where(D.best_0 > 0); D["new"] = np.fmax(D.old.values, U.values); C = ["HT", "V", "V+A", "V+R", "C"]; rows = []


def day(b, d):
    E = D[D[b].notna()]; E = E[E.groupby("day").y.transform("size") > 1000].assign(lb=lambda x: np.log(x[b])); Q = E[(E.day < d) & ~E.day.isin(SEEN)].sample(20000, random_state=0); t = E[E.day == d]; out = {}
    for c in C: w = lad(Q[["lb", c]].values, Q.y); out[c] = np.abs(w[0] + t[["lb", c]].values @ w[1:] - t.y.values)
    w = lad(Q[["lb"]].values, Q.y); out["bid"] = np.abs(w[0] + t.lb.values * w[1] - t.y.values); return pd.DataFrame(out).assign(day=d)


for b in ("old", "new"):
    E = pd.concat(Parallel(n_jobs=6)(delayed(day)(b, d) for d in dec)); S = E.groupby("day")[["bid", *C]].sum(); rng = np.random.default_rng(0); I = [rng.integers(0, 20, 20) for _ in range(1000)]
    for c in C[1:]:
        g = lambda s: 1 - s[c].sum() / s["HT"].sum(); z = [g(S.iloc[i]) for i in I]; rows.append(dict(bids=b, conf=c, gain=g(S), lo=np.quantile(z, .025), hi=np.quantile(z, .975), n=len(E), days=len(S), mae_bid=E.bid.mean(), mae_ht=E.HT.mean(), mae=E[c].mean(), up=int((1 - S[c] / S["HT"] > 0).sum())))
T = pd.DataFrame(rows); T.to_csv(f"{R}/ph33/december.csv", index=False); print(T.round(4).to_string()); x = D[D.day.isin(dec)]; print("offerta piu' alta cambiata in", round(((x.new > x.old * (1 + 1e-12)) | (x.old.isna() & x.new.notna())).mean(), 4), "degli slot di dicembre")
