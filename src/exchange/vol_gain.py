"""PH13: does the gain from exchange data (C) track ETH volatility? Uses saved no-P predictions."""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr**2)])
sl = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start"])
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d{D}/preds/fold{k}_d{D}.parquet").assign(fold=k) for k in range(4)])
P = P.merge(sl, on="slot")
cut = P.t_start.values - D - t0
P["s60"] = np.sqrt(c2[cut] - c2[cut - 60])
P["day"] = pd.to_datetime(P.t_start, unit="s").dt.floor("D")
P["eHT"] = (P.y - P["G_H+P+T"]).abs(); P["eHCT"] = (P.y - P["G_H+C+P+T"]).abs()
dd = P.groupby(["fold", "day"]).agg(eHT=("eHT", "mean"), eHCT=("eHCT", "mean"), n=("y", "size")).reset_index()
d0 = ((dd.day - pd.Timestamp(t0, unit="s")).dt.days).values
dd["sig"] = [np.sqrt(c2[(k + 1) * 86400] - c2[k * 86400]) for k in d0]
dd["g"] = 1 - dd.eHCT / dd.eHT
rho = spearmanr(dd.g, dd.sig).statistic
rng = np.random.default_rng(0); wk = (d0 // 7); W = np.unique(wk); bs = []
for _ in range(2000):
    pick = rng.choice(W, len(W)); idx = np.concatenate([np.where(wk == w)[0] for w in pick])
    bs.append(spearmanr(dd.g.values[idx], dd.sig.values[idx]).statistic)
lo, hi = np.percentile(bs, [2.5, 97.5])
print(f"Δ={D} days={len(dd)} spearman={rho:.3f} CI=[{lo:.3f},{hi:.3f}]")
print(dd.groupby("fold").agg(sig=("sig", "mean"), g=("g", "mean")).round(4).to_string())
# fold gain recomputed from slot level, and partial: rank corr within fold
for k in range(4):
    s = dd[dd.fold == k]; print(f"fold {k} within-fold spearman {spearmanr(s.g, s.sig).statistic:.3f}")
P["dec"] = P.groupby("fold").s60.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
t = P.groupby("dec").apply(lambda s: pd.Series({"eHT": s.eHT.mean(), "eHCT": s.eHCT.mean()}))
t["gain"] = 1 - t.eHCT / t.eHT; t["abs_red"] = t.eHT - t.eHCT
print(t.round(4).to_string()); print("overall abs red", round(P.eHT.mean() - P.eHCT.mean(), 4), "share of total reduction in top decile",
      round(t.abs_red.iloc[-1] / t.abs_red.sum(), 3))
dd.to_csv(f"{ROOT}/results/noP/robust/vol_gain_days_d{D}.csv", index=False); t.to_csv(f"{ROOT}/results/noP/robust/vol_gain_dec_d{D}.csv")
