"""PH33 B: calibrated highest bid with Ultra Sound, as PH30 (earlier test days only) and its two variants.
The median regression is solved by lad_fast.lad, which gives the same optimum as the solver of PH30.
python src/bids/ph33_calib.py ever|lodo|live|old [jobs] -> results/noP/robust/ph33/calib_<mode>.parquet
ever: bids of Xatu and Ultra Sound; lodo: same bids, calibrated on all other days; live: last bid of each builder at the other relays, Ultra Sound as in ever; old: without Ultra Sound (code check, must give PH30)."""
import os, sys, glob, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [e.path for e in os.scandir(f"{ROOT}/src") if e.is_dir()]; from relayscan_us import SEEN; from lad_fast import lad
R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph33"; os.makedirs(OUT, exist_ok=True); MODE = sys.argv[1]; J = int(sys.argv[2]) if len(sys.argv) > 2 else 6
HT, HCT = "G_H+P+T", "G_H+C+P+T"; TAUS = (-4, -2, 0)


def load(d):
    L = []
    for k in range(4):
        p = pd.read_parquet(f"{ROOT}/results/noP/d{d}/preds/fold{k}_d{d}.parquet", columns=["slot", "y", HT, HCT]).assign(fold=k)
        for s in range(3): p[f"gru{d}_{s}"] = np.load(f"{R}/d{d}/preds/fold{k}_N2_GRU_s{s}.npy")
        L.append(p)
    return pd.concat(L).set_index("slot")


P = load(0).join(load(12)[[f"gru12_{s}" for s in range(3)]]); P["day"] = pd.to_datetime(1606824023 + 12 * P.index.values, unit="s").strftime("%Y-%m-%d")
P = P[(P.groupby("day").y.transform("size") > 1000) & ~P.day.isin(SEEN)]; days = sorted(P.day.unique()); assert len(days) == 112
X = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/bids_live/{d}.parquet") for d in days]); X = X[~X.index.duplicated()].reindex(P.index); base = "live" if MODE == "live" else "ever"
SP = {f"bid{t}": (t, []) for t in TAUS} | {"bid+HT": (0, [HT]), "bid+HCT": (0, [HCT])} | {f"bid+gru{s}": (0, [f"gru0_{s}"]) for s in range(3)}


def fit(D, key, d):
    t, x = SP[key]; c = [f"l_{t}"] + x; E = D[D[c[0]].notna()]; trn = E[E.day != d] if MODE == "lodo" else E[E.day < d]
    trn = trn.sample(min(len(trn), 20000), random_state=0); tst = E[E.day == d]
    b = lad(trn[c], trn.y); return pd.Series(np.abs(b[0] + tst[c].values @ b[1:] - tst.y.values), index=tst.index)


def table(dd):
    D = P.copy()
    if MODE == "old": U = pd.DataFrame(np.nan, index=P.index, columns=["us_-4", "us_-2", "us_0", "n"])
    else: U = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/bids_us/{d}.parquet") for d in dd]).groupby(level=0).max().reindex(P.index)
    for t in TAUS:
        v = np.fmax(X[f"{base}_{t}"].values, U[f"us_{t}"].values); D[f"b_{t}"] = v; D[f"old_{t}"] = X[f"{base}_{t}"].values; D[f"us_{t}"] = U[f"us_{t}"].values; D[f"l_{t}"] = np.log(np.where(v > 0, v, np.nan))
    D["n_us"] = U.n.values; return D


have = lambda dd: all(os.path.exists(f"{ROOT}/data/proc/bids_us/{d}.parquet") for d in dd)
todo = [days] if MODE == "lodo" else [[d for d in days if P.fold[P.day == d].iloc[0] == k] for k in range(4)]; res = {k: [] for k in SP}; done = []
for part in todo:
    done += part; t0 = time.time()
    while MODE != "old" and not have(done): time.sleep(3)
    w = time.time() - t0; D = table(done); jobs = [(k, d) for k in SP for d in part if MODE == "lodo" or d != days[0]]; t0 = time.time()
    for (k, _), o in zip(jobs, Parallel(n_jobs=J)(delayed(fit)(D[["day", "y", "l_-4", "l_-2", "l_0", HT, HCT, "gru0_0", "gru0_1", "gru0_2"]], k, d) for k, d in jobs)): res[k].append(o)
    print(f"{MODE}: {len(done)} giorni, attesa {w:.0f} s, calcolo {time.time()-t0:.0f} s", flush=True)
for k in SP: D["e_" + k] = pd.concat(res[k])
for h in (0, 12): D[f"e_GRU{h}"] = np.mean([np.abs(D[f"gru{h}_{s}"] - D.y) for s in range(3)], axis=0)
D["e_bid+gru"] = D[[f"e_bid+gru{s}" for s in range(3)]].mean(axis=1, skipna=False); D.drop(columns=[f"gru{h}_{s}" for h in (0, 12) for s in range(3)]).to_parquet(f"{OUT}/calib_{MODE}.parquet"); print(MODE, "salvato", len(D), flush=True)
