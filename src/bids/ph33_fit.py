"""PH33 B: LightGBM with the bids, Ultra Sound included. Same code, grid, windows and days as PH31; a window starts when its days are on disk.
python src/bids/ph33_fit.py -> results/noP/robust/ph33/fit_<window>.parquet
python src/bids/ph33_fit.py val2 -> fit_1_noval.parquet: window 2 without the three days missing from the archive in its validation set"""
import os, sys, glob, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [e.path for e in os.scandir(f"{ROOT}/src") if e.is_dir()]
from features import CexIndex, build_matrix
import run_experiments as RE
from relayscan_us import MISSING, SEEN
OUT = f"{ROOT}/results/noP/robust/ph33"; os.makedirs(OUT, exist_ok=True); RE.NJOBS = 4; VAL2 = sys.argv[1:] == ["val2"]
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet"); z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz")
cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"]); F = RE.folds(len(S)); day = pd.to_datetime(S.t_start, unit="s").dt.strftime("%Y-%m-%d").values
B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/proc/bids_live/*.parquet"))]); B = B[~B.index.duplicated()].reindex(S.slot.values)
absr = pd.Series(np.abs(np.nan_to_num(np.diff(cex.lp, prepend=cex.lp[0]), nan=0.0)))


def aligned(cut, w):                                        # as in ph31_aligned.py: bars i-w .. i-1, all closed before the cutoff
    i = cut.astype(np.int64) - cex.t0
    return dict(a_logrv=np.log(cex.cs_r2[i] - cex.cs_r2[i - w] + 1e-12), a_absret=np.abs(cex.lp[i - 1] - cex.lp[i - 1 - w]),
                a_maxjump=absr.rolling(w, min_periods=1).max().values[i - 1], a_logvol=np.log1p(cex.cs_vol[i] - cex.cs_vol[i - w]),
                a_logtrades=np.log1p(cex.cs_tr[i] - cex.cs_tr[i - w]))


XX = {}
for t in (4, 2, 0):
    X = build_matrix(S, cex, t).drop(columns="fee_recipient")
    if t:
        for n, v in aligned((S.t_start - t).values, 12 - t).items(): X[n] = v
    q = "0" if t == 0 else f"-{t}"
    for b in ("ever", "live"): X[f"q_{b}"] = np.log(B[f"{b}_{q}"].where(B[f"{b}_{q}"] > 0)).values
    XX[t] = X
ok = XX[4].y.notna().values & (np.arange(len(S)) >= RE.SEQ_LEN + 1) & ~np.isin(day, list(SEEN))
CONF = {4: {"HT+C+A+B": "htcaq", "HT+B": "htq"}, 2: {"HT+C+A+B": "htcaq", "HT+B": "htq"}, 0: {"HT+C+B": "htcq", "HT+B": "htq"}}


def fit(t, k, name):
    t0 = time.time(); X = XX[t]; c = [x for x in X if x[1:2] == "_" and x[0] in CONF[t][name]]; tr, va, te = (i[ok[i]] for i in F[k])
    if VAL2: va = va[~np.isin(day[va], list(MISSING))]; assert (pd.Series(day[va]).value_counts() > 1000).sum() == 11
    m, info = RE.fit_lgb(X, c, tr, va); e = np.abs(m.predict(X.loc[te, c]) - X.y.values[te])
    print(t, k, name, len(c), info, round(e.mean(), 4), round(time.time() - t0), "s", flush=True); return t, k, name, te, e


# check of the code path: with the old bids the saved PH31 errors must come back
if not VAL2:
    _, _, _, te, e = fit(0, 1, "HT+B"); O = pd.read_parquet(f"{ROOT}/results/noP/robust/ph31/errors.parquet", columns=["slot", "delta", "fold", "HT+B"]); O = O[(O.delta == 0) & (O.fold == 1)]
    assert (O.slot.values == S.slot.values[te]).all(); print("controllo del codice: scarto massimo dagli errori salvati", np.abs(O["HT+B"].values - e).max(), flush=True); assert np.abs(O["HT+B"].values - e).max() < 1e-9

for k in ([1] if VAL2 else range(4)):
    need = sorted(d for d in set(day[np.concatenate(F[k])]) - MISSING - SEEN if d >= "2025-12-01"); t0 = time.time()
    while not all(os.path.exists(f"{ROOT}/data/proc/bids_us/{d}.parquet") for d in need): time.sleep(3)
    U = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/proc/bids_us/*.parquet"))]).groupby(level=0).max().reindex(S.slot.values)
    for t in (4, 2, 0):
        q = "0" if t == 0 else f"-{t}"; v = np.fmax(B[f"ever_{q}"].values, U[f"us_{q}"].values); XX[t]["q_ever"] = np.log(np.where(v > 0, v, np.nan))
    print(f"finestra {k+1}: {len(need)} giorni, attesa {time.time()-t0:.0f} s", flush=True)
    res = Parallel(n_jobs=4, prefer="threads")(delayed(fit)(t, k, n) for t in (4, 2, 0) for n in CONF[t])
    D = pd.concat([pd.DataFrame(dict(slot=S.slot.values[te], day=day[te], delta=t, conf=n, err=e)) for t, _, n, te, e in res])
    D.to_parquet(f"{OUT}/fit_{k}{'_noval' if VAL2 else ''}.parquet"); print(f"finestra {k+1} salvata", flush=True)
