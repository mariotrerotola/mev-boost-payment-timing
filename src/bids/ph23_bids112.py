"""PH23: bid results on the 112 test days not used to set the criteria, GRU averaged over three seeds.
python src/bids/ph23_bids112.py -> results/noP/robust/ph23/{folds.csv, report.md}"""
import glob, os, sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph23"
os.makedirs(OUT, exist_ok=True)
import datetime as dt
SEEN = sorted(dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet"))
HT, HCT = "G_H+P+T", "G_H+C+P+T"          # P is empty in results/noP
def load(d):
    L = []
    for k in range(4):
        p = pd.read_parquet(f"{ROOT}/results/noP/d{d}/preds/fold{k}_d{d}.parquet", columns=["slot", "y", HT, HCT]).assign(fold=k)
        assert np.allclose(p.y, np.load(f"{R}/d{d}/preds/fold{k}_y.npy"))
        for s in range(3): p[f"gru{d}_{s}"] = np.load(f"{R}/d{d}/preds/fold{k}_N2_GRU_s{s}.npy")
        L.append(p)
    return pd.concat(L).set_index("slot")
P = load(0).join(load(12)[[f"gru12_{s}" for s in range(3)]])
P["day"] = pd.to_datetime(1606824023 + 12 * P.index.values, unit="s").strftime("%Y-%m-%d")
P = P[P.groupby("day").y.transform("size") > 1000]
assert P.day.nunique() == 120 and len(SEEN) == 8 and set(SEEN) <= set(P.day), (P.day.nunique(), SEEN)
P = P[~P.day.isin(SEEN)]; days = sorted(P.day.unique()); assert len(days) == 112
B = pd.concat([pd.read_parquet(f"{R}/bids_days/{d}.parquet") for d in sorted({x for d in days for x in (d,)})])
B = B[~B.index.duplicated()]
D = P.join(B[[c for c in B if c.startswith("best_")]], how="left"); n_slots = len(D)
v = np.exp(D.y); L = [f"# PH23\n", f"giorni {len(days)}, slot {n_slots}, esclusi {SEEN}"]
for t in (-4, -2, 0, 2): L.append(f"tau {t}: copertura {D[f'best_{t}'].notna().mean():.4f}, offerta > pagamento {(D[f'best_{t}'] > v * (1 + 1e-9)).mean():.4f}")
for t in (-4, -2, 0, 2): D[f"lb{t}"] = np.log(D[f"best_{t}"].where(D[f"best_{t}"] > 0))
SPECS = {"bid-4": (-4, []), "bid-2": (-2, []), "bid0": (0, []), "bid2": (2, []), "bid+HT": (0, [HT]), "bid+HCT": (0, [HCT]),
         **{f"bid+gru{s}": (0, [f"gru0_{s}"]) for s in range(3)}}
def fit(name, d, fwd):
    t, x = SPECS[name]; cols = [f"lb{t}"] + x; E = D[D[f"lb{t}"].notna()]
    trn = E[E.day < d] if fwd else E[E.day != d]
    if fwd and len(trn) < 5000: return None
    trn = trn.sample(min(len(trn), 20000), random_state=0); tst = E[E.day == d]
    q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[cols], trn.y)
    return pd.Series(np.abs(q.predict(tst[cols]) - tst.y.values), index=tst.index)
def ci(F, a, b, reps=2000):
    g = F.dropna(subset=[a, b]).groupby("day")[[a, b]].sum(); sa, sb = g[a].values, g[b].values; rng = np.random.default_rng(0)
    bs = [1 - sa[i].sum() / sb[i].sum() for i in (rng.integers(0, len(sa), len(sa)) for _ in range(reps))]
    return 1 - sa.sum() / sb.sum(), *np.percentile(bs, [2.5, 97.5])
allrows = []
for mode in ("lodo", "forward"):
    names = [n for n in SPECS if not (mode == "forward" and n == "bid2")]
    jobs = [(n, d) for n in names for d in days]
    out = Parallel(n_jobs=10)(delayed(fit)(n, d, mode == "forward") for n, d in jobs)
    E = D[["day", "fold"]].copy()
    for n in names: E[n] = pd.concat([o for (m, _), o in zip(jobs, out) if m == n and o is not None])
    for h in (0, 12): E[f"GRU{h}"] = np.mean([np.abs(D[f"gru{h}_{s}"] - D.y) for s in range(3)], axis=0)
    E["bid+gru"] = E[[f"bid+gru{s}" for s in range(3)]].mean(axis=1, skipna=False)
    for k, F in list(E.groupby("fold")) + [("all", E)]:
        r = dict(mode=mode, fold=k)
        for t in (-4, -2, 0, 2):
            if f"bid{t}" not in F: continue
            G = F[F[f"bid{t}"].notna()]; r |= {f"bid{t}": G[f"bid{t}"].mean(), f"GRU12@{t}": G.GRU12.mean(), f"GRU0@{t}": G.GRU0.mean()}
        for lab, a, b in (("b", "bid+gru", "bid0"), ("c", "bid+HCT", "bid+HT")): r[lab], r[lab + "_lo"], r[lab + "_hi"] = ci(F, a, b)
        allrows.append(r)
T = pd.DataFrame(allrows); T.to_csv(f"{OUT}/folds.csv", index=False)
for mode, F in T[T.fold != "all"].groupby("mode"):
    a = (F.bid0 <= 0.6 * F["GRU0@0"]).sum(); b = ((F.b >= .02) & (F.b_lo > 0)).sum(); c = ((F.c >= .02) & (F.c_lo > 0)).sum()
    w4, w2 = (F["bid-4"] > F["GRU12@-4"]).sum(), (F["bid-2"] > F["GRU12@-2"]).sum()
    L.append(f"{mode}: (a) k={a} (b) k={b} (c) k={c}; offerta peggiore della GRU a 12 s: -4 s {w4}/4, -2 s {w2}/4")
L.append(T.round(4).T.to_string()); open(f"{OUT}/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
