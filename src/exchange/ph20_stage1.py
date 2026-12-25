"""PH20/PH21 first stage: LightGBM on H+T plus exchange groups and the CEX-DEX gap D (PREREGISTRATION.md, PH20-PH21).
python src/exchange/ph20_stage1.py A 0            -> results/noP/robust/ph20/preds_A_d0_fold{0..3}.parquet   (PH20, seen 120 days)
python src/exchange/ph20_stage1.py A 4            -> results/noP/robust/ph20/preds_A_d4_fold{0..3}.parquet   (PH21, CEX cutoff t_s-4)
python src/exchange/ph20_stage1.py B 0 2027-01-25 -> results/noP/robust/ph20/preds_B_d0_fold5.parquet        (test 2026-12-21..END)
Needs data/proc/dex_prices/ (src/acquisition/dex.py fetch) for every block of the period."""
import os, sys, json, time, glob
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from features import CexIndex, build_matrix
from dex import dex_gap
import run_experiments as RE
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{ROOT}/results/noP/robust/ph20"; os.makedirs(OUT, exist_ok=True)
PHASE, DELTA = sys.argv[1], int(sys.argv[2]); SPD = 7200
END = "2026-11-30" if PHASE == "A" else sys.argv[3]
TEST0 = "2026-12-21"                                   # first confirmatory day (phase B)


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
    files = ["slots_2025-12-01_2026-11-30.parquet"]
    if PHASE == "B":
        files += ["slots_2026-12-01_2026-12-20.parquet", f"slots_{TEST0}_{END}.parquet"]
    S = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/{f}") for f in files], ignore_index=True)
    assert (np.diff(S.slot.values) == 1).all(), "slot gap between slot files"
    return S


t0, close, vol, trades, tb = cex_arrays(); S = slots_table()
X = build_matrix(S, CexIndex(t0, close, vol, trades), DELTA)
lp = np.log(close); idx = (S.t_start.values - DELTA).astype(np.int64) - t0
csv = np.concatenate([[0.0], np.cumsum(vol)]); cst = np.concatenate([[0.0], np.cumsum(tb)])
for w in (12, 60):
    X[f"r_ret{w}"] = lp[idx - 1] - lp[idx - 1 - w]
    v = csv[idx] - csv[idx - w]; X[f"o_imb{w}"] = np.where(v > 0, (2 * (cst[idx] - cst[idx - w]) - v) / np.maximum(v, 1e-12), 0.0)
X["d_gap"] = dex_gap(S, lp, t0, DELTA, "usdt", END)
cols = lambda p: [c for c in X if c.startswith(p)]
G = {"V": cols("c_logrv"), "A": cols("c_absret"), "J": cols("c_maxjump"), "Q": cols("c_logvol") + cols("c_logtrades"),
     "R": cols("r_ret"), "O": cols("o_imb"), "D": ["d_gap"], "a12": ["c_absret12"], "rv12": ["c_logrv12"]}
HT = cols("h_") + cols("t_"); ALL = ["V", "A", "J", "Q", "R", "O"]
if DELTA == 0:
    CONF = {"HT": [], "V": ["V"], "V+A": ["V", "A"], "V+D": ["V", "D"], "V+A+D": ["V", "A", "D"], "ALL": ALL,
            "ALL-R": [g for g in ALL if g != "R"], "ALL+D": ALL + ["D"],
            "A": ["A"], "D": ["D"], "a12": ["a12"], "rv12": ["rv12"], "a12+rv12": ["a12", "rv12"]}
else:
    CONF = {"HT": [], "V": ["V"], "V+A": ["V", "A"], "V+D": ["V", "D"]}
n = len(X); ok = X.y.notna().values & (np.arange(n) >= RE.SEQ_LEN + 1)
if PHASE == "A":
    F = RE.folds(2_628_000); meta = json.load(open(f"{ROOT}/results/noP/d0/run_meta.json"))
    hp = {m["fold"]: (m["info"]["G_H+C+P+T"]["leaves"], m["info"]["G_H+C+P+T"]["mcs"]) for m in meta if m["delta"] == 0}
    jobs = [(k, F[k]) for k in range(4)]
else:
    te0 = int(np.searchsorted(S.t_start.values, pd.Timestamp(TEST0, tz="UTC").timestamp()))
    tr = np.arange(te0 - 104 * SPD, te0 - 14 * SPD); va = np.arange(te0 - 14 * SPD, te0); te = np.arange(te0, n)
    jobs = [(5, (tr, va, te))]; hp = {}
RE.NJOBS = 4


def fit(tr, va, te, name, groups, grid):
    c = HT + [x for g in groups for x in G[g]]; t = time.time()
    m, info = RE.fit_lgb(X, c, tr, va, grid=grid)
    return name, m.predict(X.loc[te, c]), info, time.time() - t


for k, (tr, va, te) in jobs:
    trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
    if k not in hp:
        _, info = RE.fit_lgb(X, HT + [x for g in ["V", "A", "D"] for x in G[g]], trm, vam); hp[k] = (info["leaves"], info["mcs"])
        print("fold", k, "grid choice", hp[k], flush=True)
    print("fold", k, "D missing share (train/test)", round(float(X.d_gap.iloc[trm].isna().mean()), 5),
          round(float(X.d_gap.iloc[tem].isna().mean()), 5), flush=True)
    res = Parallel(n_jobs=4)(delayed(fit)(trm, vam, tem, nm, gr, [hp[k]]) for nm, gr in CONF.items())
    P = pd.DataFrame({"slot": X.slot.values[tem], "y": X.y.values[tem], "d_gap": X.d_gap.values[tem],
                      **{nm: p for nm, p, _, _ in res}})
    P.to_parquet(f"{OUT}/preds_{PHASE}_d{DELTA}_fold{k}.parquet")
    json.dump({nm: dict(info, sec=round(s)) for nm, _, info, s in res}, open(f"{OUT}/info_{PHASE}_d{DELTA}_fold{k}.json", "w"), indent=1)
    print("fold", k, "done (first-stage MAE, not a test of any rule)",
          {nm: round(float(np.abs(p - P.y).mean()), 4) for nm, p, _, _ in res}, flush=True)
