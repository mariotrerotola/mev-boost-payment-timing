"""Exploratory PH10 (PREREGISTRATION.md): 0.95 and 0.99 quantile forecasts at delta=0.

LightGBM quantile objective on H+C+P+T with the main run's hyper-parameters for G_H+C+P+T, as for the 0.1 and 0.9
quantiles of the main run. Fold 0 also refits the 0.9 quantile as a reproduction check against the stored one.
python src/tail/quantile_tail.py 2025-12-01 2026-11-30 --deltas=0 --jobs=8 -> results/robust/quantile_tail_d0.csv
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
import run_experiments as R
from features import CexIndex, build_matrix, fit_proposer_encoding, apply_proposer_encoding

ROOT = R.ROOT
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12


def pinball(y, q, a):
    e = y - q
    return float(np.mean(np.maximum(a * e, (a - 1) * e)))


def main(start, end, delta):
    tag = f"{start}_{end}"
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = R.folds(n); L0 = 1 + max(delta, 0) // 12
    X0 = build_matrix(slots, cex, delta)
    meta = {m["fold"]: m for m in json.load(open(f"{RES}/d{delta}/run_meta.json"))}
    ylog = np.log(slots.value_eth)
    os.makedirs(f"{RES}/robust/qpreds", exist_ok=True)
    rows = []
    for k, (tr, va, te) in enumerate(F):
        t0 = time.time()
        enc, cnt, mu = fit_proposer_encoding(X0.fee_recipient.iloc[tr], X0.y.iloc[tr])
        X = pd.concat([X0, apply_proposer_encoding(X0.fee_recipient, enc, cnt, mu)], axis=1)
        H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
        P = [] if "--noP" in sys.argv else ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]; cols = H + C + P + T
        ok = X.y.notna().values & (np.arange(n) >= R.SEQ_LEN + L0)
        trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
        y_te = X.y.values[tem]; hp = meta[k]["info"]["G_H+C+P+T"]; g = [(hp["leaves"], hp["mcs"])]
        out = pd.DataFrame({"slot": slots.slot.values[tem], "y": y_te})
        for q in ((0.9, 0.95, 0.99) if k == 0 else (0.95, 0.99)):
            m, info = R.fit_lgb(X, cols, trm, vam, objective="quantile", alpha=q, grid=g)
            p = m.predict(X.loc[tem, cols]); out[f"q{q}"] = p
            roll = ylog.rolling(7200, min_periods=1000).quantile(q).shift(1).values[tem]
            top = p >= np.quantile(p, 0.9)
            r = dict(fold=k, q=q, n=len(tem), it=info["it"], coverage=float((y_te <= p).mean()),
                     pin_lgb=pinball(y_te, p, q), pin_roll=pinball(y_te, roll, q), cov_roll=float((y_te <= roll).mean()),
                     cov_top_decile=float((y_te[top] <= p[top]).mean()))
            r["pin_gain"] = 1 - r["pin_lgb"] / r["pin_roll"]
            if q == 0.9:
                old = pd.read_parquet(f"{RES}/d{delta}/preds/fold{k}_d{delta}.parquet").set_index("slot")["Gq0.9"]
                r["max_abs_diff_vs_stored"] = float(np.abs(old.reindex(out.slot).values - p).max())
            rows.append(r)
            pd.DataFrame(rows).to_csv(f"{RES}/robust/quantile_tail_d{delta}.csv", index=False)
            print(r, flush=True)
        out.to_parquet(f"{RES}/robust/qpreds/fold{k}_d{delta}.parquet", index=False)
        print(f"fold {k}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], R.RUN_DELTAS[0])
