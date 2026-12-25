"""PH25: one LightGBM per information set at t_s - 4 and t_s - 2: HT, HT+C, HT+B, HT+C+B (B = log ever-best and still-live bid).
python src/bids/ph25_same_model.py -> results/noP/robust/ph25/"""
import os, sys, glob, datetime as dt, numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [e.path for e in os.scandir(f"{ROOT}/src") if e.is_dir()]
from features import CexIndex, build_matrix
import run_experiments as RE
OUT = f"{ROOT}/results/noP/robust/ph25"; os.makedirs(OUT, exist_ok=True); RE.NJOBS = 4
SEEN = [dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")]
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet"); z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz")
cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"]); B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/proc/bids_live/*.parquet"))]); B = B[~B.index.duplicated()].reindex(S.slot.values)
day = pd.to_datetime(S.t_start, unit="s").dt.strftime("%Y-%m-%d").values; F = RE.folds(len(S)); XX = {}
for t in (4, 2):
    X = build_matrix(S, cex, t).drop(columns="fee_recipient")
    for b in ("ever", "live"): X[f"q_{b}"] = np.log(B[f"{b}_{-t}"].where(B[f"{b}_{-t}"] > 0)).values
    XX[t] = X
ok = XX[4].y.notna().values & (np.arange(len(S)) >= RE.SEQ_LEN + 1) & ~np.isin(day, SEEN)
CONF = {"HT": "ht", "HT+C": "htc", "HT+B": "htq", "HT+C+B": "htcq"}
def fit(t, k, name):
    X = XX[t]; c = [x for x in X if x[1:2] == "_" and x[0] in CONF[name]]; tr, va, te = (i[ok[i]] for i in F[k])
    m, info = RE.fit_lgb(X, c, tr, va); return t, k, name, te, np.abs(m.predict(X.loc[te, c]) - X.y.values[te]), info, len(c)
res = Parallel(n_jobs=4, prefer="threads")(delayed(fit)(t, k, n) for t in (4, 2) for k in range(4) for n in CONF)
E = {}
for t, k, n, te, e, info, nc in res:
    E.setdefault((t, k), pd.DataFrame(dict(day=day[te], bid=XX[t].q_ever.notna().values[te])))[n] = e; print(t, k, n, nc, info, flush=True)
pd.concat([x.assign(tau=-t, fold=k) for (t, k), x in E.items()]).to_parquet(f"{OUT}/errors.parquet")
def ci(G, a, b):
    g = G.groupby("day")[[a, b]].sum().values; rng = np.random.default_rng(0)
    bs = [1 - g[i, 0].sum() / g[i, 1].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(2000))]; return 1 - g[:, 0].sum() / g[:, 1].sum(), *np.percentile(bs, [2.5, 97.5])
rows, L = [], ["# PH25\n"]
for t in (4, 2):
    for k in [0, 1, 2, 3, "all"]:
        G = pd.concat([E[(t, j)] for j in range(4)]) if k == "all" else E[(t, k)]; G = G[G.day.map(G.day.value_counts()) > 1000]; r = dict(tau=-t, fold=k, days=G.day.nunique(), cover=G.bid.mean()) | {n: G[n].mean() for n in CONF}
        for lab, a, b in (("d", "HT+B", "HT"), ("e", "HT+C+B", "HT+B"), ("f", "HT+C+B", "HT+C"), ("c0", "HT+C", "HT")): r[lab], r[lab + "_lo"], r[lab + "_hi"] = ci(G, a, b)
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/folds.csv", index=False)
for t, G in T[T.fold != "all"].groupby("tau"): L.append(f"tau {t}: " + ", ".join(f"({x}) k={((G[x] >= .02) & (G[x + '_lo'] > 0)).sum()}" for x in "def"))
L.append(T.round(4).T.to_string()); open(f"{OUT}/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
