"""PH15 amendment: V1 with a minimum of 5000 prior rows, V3 with a flexible volatility term.
python src/bids/bids_critic2.py -> results/noP/robust/bids_critic2.md"""
import glob, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
B = pd.concat([pd.read_parquet(f, columns=["best_0"]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth", "t_start"]).set_index("slot")
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet").assign(fold=k) for k in range(4)]).set_index("slot")
GRU, GHCT, GHT = "N2_GRU_H+C+P+T", "G_H+C+P+T", "G_H+P+T"
D = B.join(S, how="inner").join(P[["y", "fold", GRU, GHCT, GHT]], how="inner"); D = D[D.value_eth.notna() & D.best_0.notna()]
n = D.groupby("day").y.transform("size"); E = D[n > 1000].copy()
z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr**2)]); cut = E.t_start.values.astype(np.int64) - t0
E["s60"] = np.sqrt(c2[cut] - c2[cut - 60]); E["ls60"] = np.log(E.s60 + 1e-6); E["lb0"] = np.log(E.best_0)
E["dec"] = E.groupby("fold").s60.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False)).astype(int)
for j in range(1, 10): E[f"d{j}"] = (E.dec == j).astype(float)
E["lbxs"] = E.lb0 * (E.ls60 - E.ls60.mean()); E["e_GRU"] = (E[GRU] - E.y).abs()
days = sorted(E.day.unique()); out = [f"giorni pieni={len(days)} slot={len(E)}"]
def fit(trn, tst, cols):
    trn = trn.sample(min(len(trn), 20000), random_state=0)
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[cols], trn.y)
    return pd.Series(np.abs(q.predict(tst[cols]) - tst.y.values), index=tst.index)
def run(cols, mode):
    X = E[["day", "y"] + cols]
    jobs = [(X[X.day != d], X[X.day == d]) for d in days] if mode == "lodo" else [(X[X.day < d], X[X.day == d]) for d in days[1:]]
    return pd.concat(Parallel(n_jobs=8)(delayed(fit)(a, b, cols) for a, b in jobs))
def red(F, a, b, rng):
    g = F.groupby("day")[[a, b]].sum(); sa, sb = g[a].values, g[b].values; bs = []
    for _ in range(2000):
        i = rng.integers(0, len(sa), len(sa)); bs.append(1 - sa[i].sum() / sb[i].sum())
    return 1 - sa.sum() / sb.sum(), *np.percentile(bs, [2.5, 97.5])
# V1
combos = {"bid": ["lb0"], "bid+GRU": ["lb0", GRU], "bid+G_HCT": ["lb0", GHCT], "bid+G_HT": ["lb0", GHT]}
W = E[E.day > days[0]].copy()
for nme, c in combos.items(): W["e_" + nme] = run(c, "wf")
rng = np.random.default_rng(0); rows = []
for k, F in W.groupby("fold"):
    r = dict(fold=k, days=F.day.nunique(), n=len(F), mae_bid=F.e_bid.mean(), mae_GRU=F.e_GRU.mean(), ratio=F.e_bid.mean() / F.e_GRU.mean())
    for lab, a, b in [("b", "e_bid+GRU", "e_bid"), ("c", "e_bid+G_HCT", "e_bid+G_HT")]:
        pt, lo, hi = red(F, a, b, rng); r.update({lab: pt, lab + "_lo": lo, lab + "_hi": hi})
    rows.append(r)
T = pd.DataFrame(rows)
out.append("## V1 calibrazione in avanti (dal secondo giorno pieno)\n" + T.round(4).to_string(index=False) +
           f"\n(a) k={int((T.ratio <= 0.6).sum())} (b) k={int(((T.b >= 0.02) & (T.b_lo > 0)).sum())} (c) k={int(((T.c >= 0.02) & (T.c_lo > 0)).sum())}"
           f"  pooled mae_bid={W.e_bid.mean():.4f} mae_GRU={W.e_GRU.mean():.4f}")
# V3
dm = [f"d{j}" for j in range(1, 10)]
spec = {"HT": ["lb0", GHT], "HT+ls60": ["lb0", GHT, "ls60"], "HT+flex": ["lb0", GHT, "ls60", "lbxs"] + dm, "HCT": ["lb0", GHCT],
        "HCT+flex": ["lb0", GHCT, "ls60", "lbxs"] + dm, "bid": ["lb0"], "bid+flex": ["lb0", "ls60", "lbxs"] + dm}
for nme, c in spec.items(): E["e_" + nme] = run(c, "lodo")
m = {k: E["e_" + k].mean() for k in spec}; g = m["HT"] - m["HCT"]
out.append("## V3\n" + "  ".join(f"{k}={v:.4f}" for k, v in m.items()) +
           f"\nquota recuperata: lineare {(m['HT'] - m['HT+ls60']) / g:.3f}  flessibile {(m['HT'] - m['HT+flex']) / g:.3f}"
           f"\nguadagno residuo di C oltre la volatilità flessibile: {1 - m['HCT+flex'] / m['HT+flex']:.4f} (contro {1 - m['HCT'] / m['HT']:.4f} senza)")
rng = np.random.default_rng(0)
out.append("C dato offerta e volatilità flessibile, per fold: " + "; ".join("%.4f [%.4f, %.4f]" % red(F, "e_HCT+flex", "e_HT+flex", rng) for _, F in E.groupby("fold")))
t = E.groupby("dec").apply(lambda s: pd.Series({k: s["e_" + k].mean() for k in spec} | {"growth_med": (s.y - s.lb0).median(), "GRU": s.e_GRU.mean()}))
out.append("per decile di s60\n" + t.round(4).to_string())
open(f"{R}/bids_critic2.md", "w").write("\n\n".join(out) + "\n"); print("\n\n".join(out))
