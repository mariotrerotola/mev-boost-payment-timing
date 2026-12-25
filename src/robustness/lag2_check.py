"""PH11 (PREREGISTRATION.md): delta=0 forecast without the block of the previous slot.

History H uses slots <= s-2 (as at delta=12); Binance features keep the cutoff t_s. Base: H with slots <= s-1.
Same rows, main-run hyper-parameters for delta=0, seed 0.
python src/robustness/lag2_check.py 2025-12-01 2026-11-30 --deltas=0 --jobs=12 -> results/robust/lag2_d0.csv
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
import run_experiments as R
from robustness import lgb_fit
from features import CexIndex, build_matrix, history_features, fit_proposer_encoding, apply_proposer_encoding
from stats import block_bootstrap_ci

ROOT = R.ROOT
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12


def main(start, end):
    tag = f"{start}_{end}"
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = R.folds(n)
    Xb = build_matrix(slots, cex, 0)                       # base: history up to s-1
    H2 = history_features(slots, 12)                       # history up to s-2
    Xl = Xb.copy(); Xl[H2.columns] = H2
    meta = {m["fold"]: m for m in json.load(open(f"{RES}/d0/run_meta.json"))}
    rows = []
    for k, (tr, va, te) in enumerate(F):
        t0 = time.time()
        enc, cnt, mu = fit_proposer_encoding(Xb.fee_recipient.iloc[tr], Xb.y.iloc[tr])
        Pf = apply_proposer_encoding(Xb.fee_recipient, enc, cnt, mu)
        ok = Xb.y.notna().values & (np.arange(n) >= R.SEQ_LEN + 2)
        trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
        y = Xb.y.values; e = {}
        for vname, X0 in (("base", Xb), ("lag2", Xl)):
            X = pd.concat([X0, Pf], axis=1)
            H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
            P = [] if "--noP" in sys.argv else ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]
            for base, cols in (("G_H+P+T", H + P + T), ("G_H+C+P+T", H + C + P + T)):
                hp = meta[k]["info"][base]
                m, _ = lgb_fit(X.loc[trm, cols], y[trm], X.loc[vam, cols], y[vam], hp["leaves"], hp["mcs"], 0)
                e[(vname, base)] = np.abs(m.predict(X.loc[tem, cols]) - y[tem])
        for vname in ("base", "lag2"):
            d = e[(vname, "G_H+C+P+T")] - e[(vname, "G_H+P+T")]
            lo, hi = block_bootstrap_ci(d)
            rows.append(dict(fold=k, variant=vname, n=len(tem), mae_HPT=e[(vname, "G_H+P+T")].mean(),
                             mae_HCPT=e[(vname, "G_H+C+P+T")].mean(),
                             cex_gain=1 - e[(vname, "G_H+C+P+T")].mean() / e[(vname, "G_H+P+T")].mean(),
                             ci_lo=lo, ci_hi=hi))
        pd.DataFrame(rows).to_csv(f"{RES}/robust/lag2_d0.csv", index=False)
        print(f"fold {k}: {time.time()-t0:.0f}s", flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
