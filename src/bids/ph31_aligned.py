"""PH31: exchange features on [t_s-12, cutoff) at 4 and 2 s, and the same-model grid HT/HT+C/HT+B/HT+C+B at t_s.
python src/bids/ph31_aligned.py -> results/noP/robust/ph31/"""
import os, sys, glob, time, datetime as dt, numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [e.path for e in os.scandir(f"{ROOT}/src") if e.is_dir()]
from features import CexIndex, build_matrix
import run_experiments as RE
OUT = f"{ROOT}/results/noP/robust/ph31"; os.makedirs(OUT, exist_ok=True); RE.NJOBS = 4
SEEN = [dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")]
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet"); z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz")
cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{ROOT}/data/proc/bids_live/*.parquet"))]); B = B[~B.index.duplicated()].reindex(S.slot.values)
day = pd.to_datetime(S.t_start, unit="s").dt.strftime("%Y-%m-%d").values; F = RE.folds(len(S))
absr = pd.Series(np.abs(np.nan_to_num(np.diff(cex.lp, prepend=cex.lp[0]), nan=0.0)))

def aligned(cut, w):
    i = cut.astype(np.int64) - cex.t0                       # bars i-w .. i-1, all closed before the cutoff
    return dict(a_logrv=np.log(cex.cs_r2[i] - cex.cs_r2[i - w] + 1e-12), a_absret=np.abs(cex.lp[i - 1] - cex.lp[i - 1 - w]),
                a_maxjump=absr.rolling(w, min_periods=1).max().values[i - 1], a_logvol=np.log1p(cex.cs_vol[i] - cex.cs_vol[i - w]),
                a_logtrades=np.log1p(cex.cs_tr[i] - cex.cs_tr[i - w]))
XX = {}
for t in (4, 2, 0):
    X = build_matrix(S, cex, t).drop(columns="fee_recipient"); cut = (S.t_start - t).values
    A = aligned(cut, 12 - t)
    if t == 0:                                              # check: at t_s the aligned window is the existing 12 s one
        for n, c in (("a_logrv", "c_logrv12"), ("a_absret", "c_absret12"), ("a_maxjump", "c_maxjump12"), ("a_logvol", "c_logvol12"), ("a_logtrades", "c_logtrades12")):
            assert np.allclose(A[n], X[c].values, equal_nan=True), n
        print("controllo finestra a t_s: identica", flush=True)
    else:
        for n, v in A.items(): X[n] = v
    q = "0" if t == 0 else f"-{t}"
    for b in ("ever", "live"): X[f"q_{b}"] = np.log(B[f"{b}_{q}"].where(B[f"{b}_{q}"] > 0)).values
    XX[t] = X
ok = XX[4].y.notna().values & (np.arange(len(S)) >= RE.SEQ_LEN + 1) & ~np.isin(day, SEEN)
CONF = {4: {"HT+C+A": "htca", "HT+C+A+B": "htcaq"}, 2: {"HT+C+A": "htca", "HT+C+A+B": "htcaq"}, 0: {"HT": "ht", "HT+C": "htc", "HT+B": "htq", "HT+C+B": "htcq"}}

def fit(t, k, name):
    t0 = time.time(); X = XX[t]; c = [x for x in X if x[1:2] == "_" and x[0] in CONF[t][name]]; tr, va, te = (i[ok[i]] for i in F[k])
    m, info = RE.fit_lgb(X, c, tr, va); e = np.abs(m.predict(X.loc[te, c]) - X.y.values[te])
    print(t, k, name, len(c), info, round(e.mean(), 4), round(time.time() - t0), "s", flush=True); return t, k, name, te, e
res = Parallel(n_jobs=4, prefer="threads")(delayed(fit)(t, k, n) for t in (4, 2, 0) for k in range(4) for n in CONF[t])
E = {}
for t, k, n, te, e in res: E.setdefault((t, k), pd.DataFrame(dict(slot=S.slot.values[te], day=day[te], bid=XX[t].q_ever.notna().values[te])))[n] = e
P = pd.read_parquet(f"{ROOT}/results/noP/robust/ph25/errors.parquet")
for t in (4, 2):
    for k in range(4):
        p = P[(P.tau == -t) & (P.fold == k)]; assert (p.day.values == E[(t, k)].day.values).all()
        for n in ("HT", "HT+C", "HT+B", "HT+C+B"): E[(t, k)][n] = p[n].values
D = pd.concat([x.assign(delta=t, fold=k) for (t, k), x in E.items()]); D.to_parquet(f"{OUT}/errors.parquet"); print("salvato", len(D))
