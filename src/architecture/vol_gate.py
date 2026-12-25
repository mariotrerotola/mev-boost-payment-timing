"""PH18: architecture gain by volatility decile and a two-parameter volatility gate, delta 0, all test slots."""
import os, numpy as np, pandas as pd
from scipy.optimize import minimize
import os, sys; sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import block_bootstrap_ci
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start"]).set_index("slot")
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet").assign(fold=k) for k in range(4)]).set_index("slot")
E = P.join(S, how="inner").sort_values("t_start")
z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr**2)]); cut = E.t_start.values.astype(np.int64) - t0
E["ls60"] = np.log(np.sqrt(c2[cut] - c2[cut - 60]) + 1e-6)
E["dec"] = E.groupby("fold").ls60.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)).astype(int)
GRU, MLP, MLPH, G, GH = "N2_GRU_H+C+P+T", "N1_MLP_H+C+P+T", "N1_MLP_H+P+T", "G_H+C+P+T", "G_H+P+T"
for c in (GRU, MLP, MLPH, G, GH): E["e_" + c] = (E[c] - E.y).abs()
E["day"] = pd.to_datetime(E.t_start, unit="s").dt.floor("D")
def red(F, a, b):  # relative MAE reduction of a vs b and block CI of the difference
    d = (F["e_" + b] - F["e_" + a]).values; lo, hi = block_bootstrap_ci(d); m = F["e_" + b].mean()
    return d.mean() / m, lo / m, hi / m
out = []
for name, a, b in [("GRU vs G", GRU, G), ("MLP vs G", MLP, G), ("C in G", G, GH), ("C in MLP", MLP, MLPH)]:
    for k, F in E.groupby("fold"):
        T = F[F.dec == 9]; r = red(T, a, b)
        out.append(dict(test=name, fold=k, top_red=r[0], top_lo=r[1], top_hi=r[2], all_red=red(F, a, b)[0]))
    t = E.groupby("dec").apply(lambda F: 1 - F["e_" + a].mean() / F["e_" + b].mean()); print(name, "per decile", t.round(4).tolist())
# (c) gate
days = sorted(E.day.unique()); g = pd.Series(np.nan, index=E.index); x = np.array([2.0, 0.0])
def loss(p, F): w = 1 / (1 + np.exp(-(p[0] + p[1] * F.ls60.values))); return np.abs((1 - w) * F[GH].values + w * F[G].values - F.y.values).mean()
for i in range(7, len(days), 7):
    trn = E[E.day < days[i]]; trn = trn.sample(min(len(trn), 200000), random_state=0)
    x = minimize(loss, x, args=(trn,), method="Nelder-Mead").x
    m = (E.day >= days[i]) & (E.day < days[min(i + 7, len(days) - 1)] if i + 7 < len(days) else E.day >= days[i])
    w = 1 / (1 + np.exp(-(x[0] + x[1] * E.loc[m, "ls60"].values))); g[m] = w; print(days[i].date(), x.round(3), round(w.mean(), 3))
E["gate"] = g; F0 = E[E.gate.notna()].copy(); F0["e_gated"] = ((1 - F0.gate) * F0[GH] + F0.gate * F0[G] - F0.y).abs()
for k, F in F0.groupby("fold"):
    r = red(F, "gated", G); rt = red(F[F.dec == 9], "gated", G)
    out.append(dict(test="gate vs G", fold=k, top_red=rt[0], top_lo=rt[1], top_hi=rt[2], all_red=r[0], all_lo=r[1], all_hi=r[2]))
O = pd.DataFrame(out); O.to_csv(f"{R}/vol_gate.csv", index=False); print(O.round(4).to_string())
