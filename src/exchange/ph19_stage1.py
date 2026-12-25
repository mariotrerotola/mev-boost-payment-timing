"""PH19 first stage: LightGBM on H+T plus groups of exchange features, delta 0.
python src/exchange/ph19_stage1.py A   -> results/noP/robust/ph19/preds_A_fold{0..3}.parquet  (seen 120 days)
python src/exchange/ph19_stage1.py B   -> results/noP/robust/ph19/preds_B_fold4.parquet       (2026-12-01..12-20)"""
import os, sys, json, time, glob
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from features import CexIndex, build_matrix
import run_experiments as RE
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{ROOT}/results/noP/robust/ph19"; os.makedirs(OUT, exist_ok=True)
PHASE = sys.argv[1]; SPD = 7200; END = "2026-11-30" if PHASE == "A" else "2026-12-20"
GENESIS = 1606824023

def cex_arrays(start="2025-12-01", end=END):
    f = f"{ROOT}/data/proc/cex_tb_{start}_{end}.npz"
    if os.path.exists(f):
        z = np.load(f); return int(z["t0"]), z["close"], z["vol"], z["trades"], z["tb"]
    ts = lambda d: int(pd.Timestamp(d, tz="UTC").timestamp())
    t0 = ts(start) - 86400; n = ts(end) + 86400 - t0
    close = np.full(n, np.nan); vol = np.zeros(n); tr = np.zeros(n); tb = np.zeros(n)
    for day in pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=1), end).strftime("%Y-%m-%d"):
        k = pd.read_csv(f"{ROOT}/data/raw/binance/ETHUSDT-1s-{day}.csv", header=None, usecols=[0, 4, 5, 8, 9])
        ot = k[0].values; ot = ot // 1_000_000 if ot.max() > 1e14 else ot // 1000; i = ot - t0; ok = (i >= 0) & (i < n)
        close[i[ok]] = k[4].values[ok]; vol[i[ok]] = k[5].values[ok]; tr[i[ok]] = k[8].values[ok]; tb[i[ok]] = k[9].values[ok]
    print("cex bar share", np.isfinite(close).mean(), flush=True)
    close = pd.Series(close).ffill().values
    np.savez_compressed(f, t0=t0, close=close, vol=vol, trades=tr, tb=tb); return t0, close, vol, tr, tb

def slots_table():
    S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet")
    if PHASE == "B":
        S = pd.concat([S, pd.read_parquet(f"{ROOT}/data/proc/slots_2026-12-01_2026-12-20.parquet")], ignore_index=True)
        assert (np.diff(S.slot.values) == 1).all()
    return S

t0, close, vol, trades, tb = cex_arrays(); S = slots_table()
X = build_matrix(S, CexIndex(t0, close, vol, trades), 0)
idx = (S.t_start.values - 0).astype(np.int64) - t0; lp = np.log(close)
csv = np.concatenate([[0.0], np.cumsum(vol)]); cst = np.concatenate([[0.0], np.cumsum(tb)])
for w in (12, 60):
    X[f"r_ret{w}"] = lp[idx - 1] - lp[idx - 1 - w]
    v = csv[idx] - csv[idx - w]; X[f"o_imb{w}"] = np.where(v > 0, (2 * (cst[idx] - cst[idx - w]) - v) / np.maximum(v, 1e-12), 0.0)
cols = lambda p: [c for c in X if c.startswith(p)]
G = {"V": cols("c_logrv"), "A": cols("c_absret"), "J": cols("c_maxjump"), "Q": cols("c_logvol") + cols("c_logtrades"),
     "R": cols("r_ret"), "O": cols("o_imb")}
HT = cols("h_") + cols("t_"); ALL = ["V", "A", "J", "Q", "R", "O"]
CONF = {"HT": [], "V": ["V"], **{f"V+{g}": ["V", g] for g in "AJQRO"}, "C": ["V", "A", "J", "Q"], "ALL": ALL,
        **{f"ALL-{g}": [x for x in ALL if x != g] for g in ALL}}
n = len(X); ok = X.y.notna().values & (np.arange(n) >= RE.SEQ_LEN + 1)
if PHASE == "A":
    F = RE.folds(2_628_000); meta = json.load(open(f"{ROOT}/results/noP/d0/run_meta.json"))
    hp = {m["fold"]: (m["info"]["G_H+C+P+T"]["leaves"], m["info"]["G_H+C+P+T"]["mcs"]) for m in meta if m["delta"] == 0}
    jobs = [(k, F[k]) for k in range(4)]
else:
    te0 = int(np.searchsorted(S.t_start.values, pd.Timestamp("2026-12-01", tz="UTC").timestamp()))
    tr = np.arange(te0 - 104 * SPD, te0 - 14 * SPD); va = np.arange(te0 - 14 * SPD, te0); te = np.arange(te0, n)
    jobs = [(4, (tr, va, te))]; hp = {}
RE.NJOBS = 4
def fit(k, tr, va, te, name, groups, grid):
    c = HT + [x for g in groups for x in G[g]]; t = time.time()
    m, info = RE.fit_lgb(X, c, tr, va, grid=grid)
    return name, m.predict(X.loc[te, c]), info, time.time() - t
for k, (tr, va, te) in jobs:
    trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
    if k not in hp:
        _, info = RE.fit_lgb(X, HT + [x for g in CONF["C"] for x in G[g]], trm, vam); hp[k] = (info["leaves"], info["mcs"])
        print("fold", k, "grid choice", hp[k], flush=True)
    res = Parallel(n_jobs=4)(delayed(fit)(k, trm, vam, tem, nm, gr, [hp[k]]) for nm, gr in CONF.items())
    P = pd.DataFrame({"slot": X.slot.values[tem], "y": X.y.values[tem], **{nm: p for nm, p, _, _ in res}})
    P.to_parquet(f"{OUT}/preds_{PHASE}_fold{k}.parquet")
    json.dump({nm: dict(info, sec=round(s)) for nm, _, info, s in res}, open(f"{OUT}/info_{PHASE}_fold{k}.json", "w"), indent=1)
    print("fold", k, "done", {nm: round(float(np.abs(p - P.y).mean()), 4) for nm, p, _, _ in res}, flush=True)
