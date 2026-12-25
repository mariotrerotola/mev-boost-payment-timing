"""Post-hoc PH8 (PREREGISTRATION.md): block-timing features from Xatu canonical_beacon_block. Not preregistered.

Features B, known at the cutoff (same lag L0 as the history features):
  b_miss1   slot s-L0 has no canonical block (missed)
  b_missrun length of the run of missed slots ending at s-L0  (time since last block = 12 * (run + 1) s at delta=0)
  b_local1  slot s-L0 has a canonical block but no relay payload (locally built)
  b_miss64, b_local64  shares over the last 64 slots
On the ~10 days where the block table has scraper gaps (many delivered payloads without a block record), a slot
without a block record counts as a block if it has a relay payload and as unknown (NaN) otherwise.

LightGBM with the main run's hyper-parameters, seed 0, with and without B, on H+P+T and H+C+P+T.
python src/robustness/timing_check.py 2025-12-01 2026-11-30 --deltas=0 --jobs=4 -> results/robust/timing_d{delta}.csv
"""
import sys, os, json, glob, time
import numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
import run_experiments as R
from robustness import lgb_fit
from features import CexIndex, build_matrix, fit_proposer_encoding, apply_proposer_encoding
from stats import block_bootstrap_ci

ROOT = R.ROOT


def timing_features(slots, L0):
    blk = pd.concat([pd.read_parquet(f, columns=["slot"]) for f in glob.glob(f"{ROOT}/data/raw/xatu_blocks/*.parquet")])
    has = np.isin(slots.slot.values, blk.slot.unique()); pay = slots.value_eth.notna().values
    day = slots.t_start.values // 86400
    pnb = pd.Series(pay & ~has).groupby(day).transform("sum").values          # payloads without a block record, per day
    unknown = (pnb > 20) & ~has & ~pay
    miss = pd.Series(np.where(unknown, np.nan, ~(has | pay)).astype(float), index=slots.index)
    local = pd.Series(np.where(unknown, np.nan, has & ~pay).astype(float), index=slots.index)
    m0 = miss.fillna(0.0); run = m0.groupby((m0 == 0).cumsum()).cumsum()
    f = pd.DataFrame({"b_miss1": miss.shift(L0), "b_missrun": run.shift(L0), "b_local1": local.shift(L0),
                      "b_miss64": miss.rolling(64, min_periods=1).mean().shift(L0),
                      "b_local64": local.rolling(64, min_periods=1).mean().shift(L0)})
    print(f"missed {np.nanmean(miss):.4f}, local {np.nanmean(local):.4f}, unknown {unknown.mean():.4f}", flush=True)
    return f


def main(start, end, delta):
    tag = f"{start}_{end}"
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = R.folds(n); L0 = 1 + max(delta, 0) // 12
    X0 = pd.concat([build_matrix(slots, cex, delta), timing_features(slots, L0)], axis=1)
    meta = {m["fold"]: m for m in json.load(open(f"{ROOT}/results/d{delta}/run_meta.json"))}
    rows = []
    for k, (tr, va, te) in enumerate(F):
        t0 = time.time()
        enc, cnt, mu = fit_proposer_encoding(X0.fee_recipient.iloc[tr], X0.y.iloc[tr])
        X = pd.concat([X0, apply_proposer_encoding(X0.fee_recipient, enc, cnt, mu)], axis=1)
        H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
        P = ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]; B = [c for c in X if c.startswith("b_")]
        ok = X.y.notna().values & (np.arange(n) >= R.SEQ_LEN + L0)
        trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
        y = X.y.values; y_te = y[tem]
        prev_miss = X.b_miss1.values[tem] == 1; prev_local = X.b_local1.values[tem] == 1
        for base, cols in [("G_H+P+T", H + P + T), ("G_H+C+P+T", H + C + P + T)]:
            hp = meta[k]["info"][base]; e = {}
            for name, cc in [("base", cols), ("plusB", cols + B)]:
                m, _ = lgb_fit(X.loc[trm, cc], y[trm], X.loc[vam, cc], y[vam], hp["leaves"], hp["mcs"], 0)
                e[name] = np.abs(m.predict(X.loc[tem, cc]) - y_te)
            lo, hi = block_bootstrap_ci(e["plusB"] - e["base"])
            rows.append(dict(delta=delta, fold=k, base=base, n=len(tem), mae_base=e["base"].mean(), mae_B=e["plusB"].mean(),
                             rel_reduction=1 - e["plusB"].mean() / e["base"].mean(), ci_lo=lo, ci_hi=hi,
                             n_prev_miss=int(prev_miss.sum()), mae_base_prev_miss=e["base"][prev_miss].mean(),
                             mae_B_prev_miss=e["plusB"][prev_miss].mean(),
                             n_prev_local=int(prev_local.sum()), mae_base_prev_local=e["base"][prev_local].mean(),
                             mae_B_prev_local=e["plusB"][prev_local].mean()))
            pd.DataFrame(rows).to_csv(f"{ROOT}/results/robust/timing_d{delta}.csv", index=False)
        print(f"delta {delta} fold {k}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], R.RUN_DELTAS[0])
