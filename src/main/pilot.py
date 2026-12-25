"""PILOT: pipeline validation only (PREREGISTRATION.md). Numbers here are not results and do not enter the paper.
python src/main/pilot.py 2025-12-01 2025-12-07
"""
import sys, os, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from features import CexIndex, build_matrix, fit_proposer_encoding, apply_proposer_encoding

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tag = f"{sys.argv[1]}_{sys.argv[2]}"
slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])

n = len(slots); spd = 7200
tr = np.arange(0, 4 * spd); va = np.arange(4 * spd, 5 * spd); te = np.arange(5 * spd, n)

fr = slots["proposer_fee_recipient"]
print("fee recipients: distinct", fr.nunique(), "| proposer pubkeys distinct", slots.proposer_pubkey.nunique(),
      "| payload slots", slots.value_eth.notna().sum())
print("share of test payload slots whose fee recipient appears in training:",
      round(fr.iloc[te].dropna().isin(set(fr.iloc[tr].dropna())).mean(), 3))


def fit_eval(X, cols, tr, va, te, shuffle=False, seed=0):
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    m = Xtr.y.notna(); mv = Xva.y.notna(); mt = Xte.y.notna()
    ytr = Xtr.y[m].values
    if shuffle:
        ytr = np.random.default_rng(seed).permutation(ytr)
    mdl = lgb.LGBMRegressor(objective="l1", n_estimators=2000, learning_rate=0.03, num_leaves=31,
                            min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            verbose=-1, random_state=seed)
    mdl.fit(Xtr.loc[m, cols], ytr, eval_set=[(Xva.loc[mv, cols], Xva.y[mv])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    p = mdl.predict(Xte.loc[mt, cols])
    return np.abs(p - Xte.y[mt].values).mean(), mdl.best_iteration_


for delta in (0, 60, -12):
    t = time.time()
    X = build_matrix(slots, cex, delta)
    enc, cnt, mu = fit_proposer_encoding(X.fee_recipient.iloc[tr], X.y.iloc[tr])
    X = pd.concat([X, apply_proposer_encoding(X.fee_recipient, enc, cnt, mu)], axis=1)
    H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
    P = ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]
    mt = X.y.iloc[te].notna()
    yte = X.y.iloc[te][mt]
    mae = lambda col: np.abs(X[col].iloc[te][mt] - yte).mean()
    out = {"B0_persist": mae("b0_persist"), "B1_med32": mae("b1_med32")}
    out["G_H+P+T"], it1 = fit_eval(X, H + P + T, tr, va, te)
    out["G_H+C+P+T"], it2 = fit_eval(X, H + C + P + T, tr, va, te)
    out["G_shuffled_y"], _ = fit_eval(X, H + C + P + T, tr, va, te, shuffle=True)
    out["const_median_train"] = np.abs(np.nanmedian(X.y.iloc[tr]) - yte).mean()
    print(f"\n[PILOT delta={delta}] n_test={mt.sum()} iters={it1},{it2} time={time.time()-t:.1f}s "
          f"nan share C={X[C].iloc[te].isna().mean().mean():.3f}")
    for k, v in out.items():
        print(f"  {k:20s} MAE={v:.4f}")
