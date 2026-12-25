"""PH15: critical checks on PH14. python src/bids/bids_critic.py -> results/noP/robust/bids_critic.md"""
import glob, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
B = pd.concat([pd.read_parquet(f).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth", "t_start"]).set_index("slot")
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet").assign(fold=k) for k in range(4)]).set_index("slot")
dup = int(B.index.duplicated().sum())
D = B.join(S, how="inner").join(P, how="inner"); D = D[D.value_eth.notna()]
z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr**2)]); cut = D.t_start.values.astype(np.int64) - t0
D["s60"] = np.sqrt(c2[cut] - c2[cut - 60]); D["ls60"] = np.log(D.s60 + 1e-6)
GRU, GHCT, GHT = "N2_GRU_H+C+P+T", "G_H+C+P+T", "G_H+P+T"
days = sorted(D.day.unique()); out = []
def fit(trn, tst, cols):
    trn = trn.sample(min(len(trn), 20000), random_state=0)
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[cols], trn.y)
    return pd.Series(np.abs(q.predict(tst[cols]) - tst.y.values), index=tst.index)
def run(E, cols, mode):
    if mode == "lodo": jobs = [(E[E.day != d], E[E.day == d]) for d in days]
    else: jobs = [(E[E.day < d], E[E.day == d]) for d in days[1:]]
    return pd.concat(Parallel(n_jobs=8)(delayed(fit)(a, b, cols) for a, b in jobs if len(b)))
def red(F, a, b, rng):
    g = F.groupby("day")[[a, b]].sum(); sa, sb = g[a].values, g[b].values; bs = []
    for _ in range(2000):
        i = rng.integers(0, len(sa), len(sa)); bs.append(1 - sa[i].sum() / sb[i].sum())
    return 1 - sa.sum() / sb.sum(), *np.percentile(bs, [2.5, 97.5])
def verdict(E, tag):
    rng = np.random.default_rng(0); rows = []
    for k, F in E.groupby("fold"):
        r = dict(fold=k, n=len(F), mae_bid=F.e_bid.mean(), mae_GRU=F.e_GRU.mean(), ratio=F.e_bid.mean() / F.e_GRU.mean())
        for lab, a, b in [("b", "e_bid+GRU", "e_bid"), ("c", "e_bid+G_HCT", "e_bid+G_HT")]:
            pt, lo, hi = red(F, a, b, rng); r.update({lab: pt, lab + "_lo": lo, lab + "_hi": hi})
        rows.append(r)
    T = pd.DataFrame(rows)
    ka = int((T.ratio <= 0.6).sum()); kb = int(((T.b >= 0.02) & (T.b_lo > 0)).sum()); kc = int(((T.c >= 0.02) & (T.c_lo > 0)).sum())
    out.append(f"## {tag}\n{T.round(4).to_string(index=False)}\n(a) k={ka}  (b) k={kb}  (c) k={kc}  pooled mae_bid={E.e_bid.mean():.4f} mae_GRU={E.e_GRU.mean():.4f}")
E = D[D.best_0.notna()].copy(); E["lb0"] = np.log(E.best_0); E["e_GRU"] = (E[GRU] - E.y).abs()
combos = {"bid": ["lb0"], "bid+GRU": ["lb0", GRU], "bid+G_HCT": ["lb0", GHCT], "bid+G_HT": ["lb0", GHT]}
# V1 walk-forward
W = E[E.day > days[0]].copy()
for n, c in combos.items(): W["e_" + n] = run(E, c, "wf")
verdict(W, "V1 calibrazione in avanti (primo giorno escluso)")
# LODO reference + V2
for n, c in combos.items(): E["e_" + n] = run(E, c, "lodo")
verdict(E, "Riferimento LODO (deve coincidere con PH14)")
ph1 = {"2026-03-20", "2026-04-05", "2026-05-20", "2026-06-05", "2026-07-20", "2026-08-05", "2026-09-20", "2026-10-05"}
verdict(E[~E.day.isin(ph1)], "V2 senza gli 8 giorni di PH1")
# V3
E["e_bid+G_HT+s60"] = run(E, ["lb0", GHT, "ls60"], "lodo")
g_c = E["e_bid+G_HT"].mean() - E["e_bid+G_HCT"].mean(); g_s = E["e_bid+G_HT"].mean() - E["e_bid+G_HT+s60"].mean()
out.append(f"## V3\nMAE offerta+G_HT={E['e_bid+G_HT'].mean():.4f}  +log s60={E['e_bid+G_HT+s60'].mean():.4f}  offerta+G_HCT={E['e_bid+G_HCT'].mean():.4f}\n"
           f"quota del guadagno di C dato le offerte recuperata da s60: {g_s / g_c:.3f}")
E["dec"] = E.groupby("fold").s60.transform(lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
t = E.groupby("dec").apply(lambda s: pd.Series({"growth_med": (s.y - s.lb0).median(), "share_bid_gt_value": (s.lb0 > s.y).mean(),
     "raw_mae": (s.y - s.lb0).abs().mean(), "e_bid": s.e_bid.mean(), "e_HT": s["e_bid+G_HT"].mean(), "e_HT_s60": s["e_bid+G_HT+s60"].mean(),
     "e_HCT": s["e_bid+G_HCT"].mean(), "e_GRU": s.e_GRU.mean()}))
out.append("per decile di s60\n" + t.round(4).to_string())
# V4
out.append(f"## V4\nslot consegnati nei giorni di test={len(D)}  con offerta a t_s={len(E)}  copertura={len(E) / len(D):.4f}  indici duplicati nei riassunti={dup}\n"
           f"MAE offerta grezza={(E.y - E.lb0).abs().mean():.4f}  quota offerta>valore={(E.lb0 > E.y).mean():.4f}  crescita mediana={(E.y - E.lb0).median():.4f}\n"
           f"prima offerta mediana={D.first_bid_rel.median():.2f} s  p10={D.first_bid_rel.quantile(.1):.2f}  p90={D.first_bid_rel.quantile(.9):.2f}")
# V5
rows = []
for tau in (-8, -4, -2, 0, 2):
    Et = D[D[f"best_{tau}"].notna()].copy(); Et["lb"] = np.log(Et[f"best_{tau}"])
    e1 = run(Et, ["lb"], "lodo"); e2 = run(Et, ["lb", GRU], "lodo")
    rows.append(dict(tau=tau, coverage=len(Et) / len(D), raw=(Et.y - Et.lb).abs().mean(), bid=e1.mean(), bid_GRU=e2.mean(), GRU=(Et[GRU] - Et.y).abs().mean()))
out.append("## V5\n" + pd.DataFrame(rows).round(4).to_string(index=False))
open(f"{R}/bids_critic.md", "w").write("\n\n".join(out) + "\n"); print("\n\n".join(out))
