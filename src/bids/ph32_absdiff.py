"""PH32: paired day-block bootstrap of (gain without bids - gain with bids) in absolute MAE. -> results/noP/robust/ph31/ph32_absdiff.csv"""
import os, numpy as np, pandas as pd
O = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/noP/robust/ph31"
D = pd.read_parquet(f"{O}/errors.parquet"); D = D[D.groupby(["delta", "day"]).slot.transform("size") > 1000]; R = []
for d in (4, 2, 0):
    A = "+A" if d else ""
    for k in ("all", 0, 1, 2, 3):
        G = D[D.delta == d]; G = G if k == "all" else G[G.fold == k]
        X = pd.DataFrame(dict(day=G.day, a=G["HT"] - G[f"HT+C{A}"], b=G["HT+B"] - G[f"HT+C{A}+B"], n=1)).groupby("day").sum().values
        i = np.random.default_rng(0).integers(0, len(X), (2000, len(X))); s = X[i].sum(1); t = X.sum(0); q = lambda z: np.percentile(z, [2.5, 97.5])
        a, b = t[0] / t[2], t[1] / t[2]; lo, hi = q((s[:, 0] - s[:, 1]) / s[:, 2]); sl, sh = q(s[:, 1] / s[:, 0])
        R.append(dict(delta=d, fold=k, days=len(X), without=a, with_=b, diff=a - b, lo=lo, hi=hi, share=b / a, share_lo=sl, share_hi=sh))
T = pd.DataFrame(R); T.to_csv(f"{O}/ph32_absdiff.csv", index=False); print(T.round(5).to_string())
z = T[T.fold == "all"].set_index("delta"); ex = {d: bool(z.lo[d] > 0 or z.hi[d] < 0) for d in (4, 2, 0)}; print("esclude zero:", ex, "-> PASSA" if ex == {4: False, 2: False, 0: True} else "-> NON PASSA")
