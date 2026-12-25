"""PH14: bid comparison on all 124 test days (summaries from src/acquisition/bids_stream.py), no-P predictions at Δ=0.
python src/bids/bids_full.py -> results/noP/robust/bids_full.csv, bids_full.md"""
import glob, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"
B = pd.concat([pd.read_parquet(f).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth", "proposer_fee_recipient", "t_start"]).set_index("slot")
P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet").assign(fold=k) for k in range(4)]).set_index("slot")
B = B.join(S, how="inner")
# PH6 and timing, per fold
D = B.join(P[["fold"]], how="inner")
has = D.pre_fr.notna()
D["fr_known"] = np.array([float(str(f).lower() in s.split(",")) if isinstance(s, str) else np.nan for f, s in zip(D.proposer_fee_recipient, D.pre_fr)], dtype=float)
tim = D.groupby("fold").agg(days=("day", "nunique"), slots=("day", "size"), first_bid_median=("first_bid_rel", "median"),
                             fr_known=("fr_known", "mean"))
D = B.join(P, how="inner"); D = D[D.value_eth.notna()]
E = D[D.best_0.notna()].copy(); E["lb0"] = np.log(E.best_0)
GRU, GHCT, GHT = "N2_GRU_H+C+P+T", "G_H+C+P+T", "G_H+P+T"   # P empty in results/noP
combos = {"bid": ["lb0"], "bid+GRU": ["lb0", GRU], "bid+G_HCT": ["lb0", GHCT], "bid+G_HT": ["lb0", GHT]}
def lodo(d, cols):
    trn = E[E.day != d]; trn = trn.sample(min(len(trn), 20000), random_state=0); tst = E[E.day == d]
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[cols], trn.y)
    return pd.Series(np.abs(q.predict(tst[cols]) - tst.y.values), index=tst.index)
for name, cols in combos.items():
    E["e_" + name] = pd.concat(Parallel(n_jobs=8)(delayed(lodo)(d, cols) for d in E.day.unique()))
E["e_GRU"] = (E[GRU] - E.y).abs()
rng = np.random.default_rng(0)
def ci(F, a, b):
    """relative reduction of mean error b->a (1 - a/b) with day-block bootstrap."""
    g = F.groupby("day")[[a, b]].agg(["sum", "count"])
    sa, sb, n = g[(a, "sum")].values, g[(b, "sum")].values, g[(a, "count")].values
    pt = 1 - sa.sum() / sb.sum(); bs = []
    for _ in range(2000):
        i = rng.integers(0, len(sa), len(sa)); bs.append(1 - sa[i].sum() / sb[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return pt, lo, hi
rows = []
for k, F in E.groupby("fold"):
    r = dict(fold=k, n=len(F), mae_bid=F.e_bid.mean(), mae_GRU=F.e_GRU.mean(), ratio_bid_GRU=F.e_bid.mean() / F.e_GRU.mean())
    for lab, a, b in [("b_GRU", "e_bid+GRU", "e_bid"), ("b_GHCT", "e_bid+G_HCT", "e_bid"), ("c_C_given_bid", "e_bid+G_HCT", "e_bid+G_HT")]:
        pt, lo, hi = ci(F, a, b); r.update({f"{lab}": pt, f"{lab}_lo": lo, f"{lab}_hi": hi})
    rows.append(r)
T = pd.DataFrame(rows).join(tim, on="fold")
T.to_csv(f"{R}/bids_full.csv", index=False)
k_a = int((T.ratio_bid_GRU <= 0.6).sum())
k_b = int(((T.b_GRU >= 0.02) & (T.b_GRU_lo > 0)).sum())
k_c = int(((T.c_C_given_bid >= 0.02) & (T.c_C_given_bid_lo > 0)).sum())
txt = ["# PH14 (124 giorni di test)", T.round(4).to_string(index=False),
       f"(a) k={k_a} -> {'passa' if k_a >= 3 else 'non passa'}", f"(b) k={k_b} -> {'passa' if k_b >= 3 else 'non passa'}",
       f"(c) k={k_c} -> {'passa' if k_c >= 3 else 'non passa'}",
       f"pooled: mae_bid={E.e_bid.mean():.4f} mae_bid+GRU={E['e_bid+GRU'].mean():.4f} mae_GRU={E.e_GRU.mean():.4f} slots={len(E)}"]
open(f"{R}/bids_full.md", "w").write("\n".join(txt) + "\n"); print("\n".join(txt))
E[["day", "fold", "y", "lb0"] + [c for c in E.columns if c.startswith("e_")]].to_parquet(f"{R}/bids_full_errors.parquet")
