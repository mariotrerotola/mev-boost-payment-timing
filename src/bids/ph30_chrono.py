"""PH30: as PH24, calibrated on earlier test days only (111 days). python src/bids/ph30_chrono.py -> results/noP/robust/ph30/"""
import os, sys, datetime as dt, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph30"; os.makedirs(OUT, exist_ok=True)
SEEN = [dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")]
HT, HCT = "G_H+P+T", "G_H+C+P+T"; TAUS = (-4, -2, 0, 2)
def load(d):
    L = []
    for k in range(4):
        p = pd.read_parquet(f"{ROOT}/results/noP/d{d}/preds/fold{k}_d{d}.parquet", columns=["slot", "y", HT, HCT]).assign(fold=k)
        for s in range(3): p[f"gru{d}_{s}"] = np.load(f"{R}/d{d}/preds/fold{k}_N2_GRU_s{s}.npy")
        L.append(p)
    return pd.concat(L).set_index("slot")
P = load(0).join(load(12)[[f"gru12_{s}" for s in range(3)]])
P["day"] = pd.to_datetime(1606824023 + 12 * P.index.values, unit="s").strftime("%Y-%m-%d")
P = P[(P.groupby("day").y.transform("size") > 1000) & ~P.day.isin(SEEN)]; days = sorted(P.day.unique()); assert len(days) == 112
B = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/bids_live/{d}.parquet") for d in days]); B = B[~B.index.duplicated()]
D = P.join(B, how="left"); v = np.exp(D.y); L = ["# PH30\n"]
for t in TAUS:
    e, l = D[f"ever_{t}"], D[f"live_{t}"]
    L.append(f"tau {t:+d}: live < ever {(l < e * (1 - 1e-12)).mean():.4f}; mediana 1 - live/ever dove diverso {(1 - l / e)[l < e * (1 - 1e-12)].median():.4f}; > pagamento: ever {(e > v * (1 + 1e-9)).mean():.4f}, live {(l > v * (1 + 1e-9)).mean():.4f}; "
             f"mediana offerta/pagamento: ever {(e / v).median():.4f}, live {(l / v).median():.4f}")
    for b in ("ever", "live"): D[f"l_{b}_{t}"] = np.log(D[f"{b}_{t}"].where(D[f"{b}_{t}"] > 0))
SP = {(b, f"bid{t}"): (t, []) for b in ("ever", "live") for t in TAUS}
for b in ("ever", "live"): SP |= {(b, "bid+HT"): (0, [HT]), (b, "bid+HCT"): (0, [HCT]), **{(b, f"bid+gru{s}"): (0, [f"gru0_{s}"]) for s in range(3)}}
def fit(key, d):
    t, x = SP[key]; lb = f"l_{key[0]}_{t}"; c = [lb] + x; E = D[D[lb].notna()]; trn = E[E.day < d]; trn = trn.sample(min(len(trn), 20000), random_state=0); tst = E[E.day == d]
    q = QuantileRegressor(quantile=.5, alpha=0, solver="highs").fit(trn[c], trn.y); return pd.Series(np.abs(q.predict(tst[c]) - tst.y.values), index=tst.index)
def ci(F, a, b):
    g = F.dropna(subset=[a, b]).groupby("day")[[a, b]].sum().values; rng = np.random.default_rng(0)
    bs = [1 - g[i, 0].sum() / g[i, 1].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(2000))]; return 1 - g[:, 0].sum() / g[:, 1].sum(), *np.percentile(bs, [2.5, 97.5])
jobs = [(k, d) for k in SP for d in days[1:]]; out = Parallel(n_jobs=10)(delayed(fit)(*j) for j in jobs); rows = []
for b in ("ever", "live"):
    E = D[["day", "fold"]].copy()
    for k in SP:
        if k[0] == b: E[k[1]] = pd.concat([o for j, o in zip(jobs, out) if j[0] == k])
    for h in (0, 12): E[f"GRU{h}"] = np.mean([np.abs(D[f"gru{h}_{s}"] - D.y) for s in range(3)], axis=0)
    E = E[E.day > days[0]]; E["bid+gru"] = E[[f"bid+gru{s}" for s in range(3)]].mean(axis=1, skipna=False)
    for k, F in [*E.groupby("fold"), ("all", E)]:
        r = dict(bid=b, fold=k, n=len(F), days=F.day.nunique(), cover=F.bid0.notna().mean(), GRU12=F.GRU12.mean(), GRU0=F.GRU0.mean()) | {f"bid{t}": F[f"bid{t}"].mean() for t in TAUS}
        for lab, x, y in (("b", "bid+gru", "bid0"), ("c", "bid+HCT", "bid+HT")): r[lab], r[lab + "_lo"], r[lab + "_hi"] = ci(F, x, y)
        rows.append(r)
E.assign(bid=b).to_parquet(f"{OUT}/errors_last.parquet"); T = pd.DataFrame(rows); T.to_csv(f"{OUT}/folds.csv", index=False)
for b, F in T[T.fold != "all"].groupby("bid"):
    L.append(f"{b}: -4 peggiore GRU12 {(F['bid-4'] > F.GRU12).sum()}/4; -2 {(F['bid-2'] > F.GRU12).sum()}/4; (a) k={(F.bid0 <= .6 * F.GRU0).sum()}; (b) k={((F.b >= .02) & (F.b_lo > 0)).sum()}; (c) k={((F.c >= .02) & (F.c_lo > 0)).sum()}")
L.append(T.round(4).T.to_string()); open(f"{OUT}/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
