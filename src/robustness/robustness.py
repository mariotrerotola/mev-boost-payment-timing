"""Post-hoc robustness checks PH2 and PH5 (PREREGISTRATION.md, 'Analisi post-hoc'). Not preregistered.

PH2  (a) LightGBM given the same per-slot inputs as the GRU, flattened as 64 lags (G_flat)
     (b) seeds 0,1,2 for G[H+C+P+T], G_flat and the GRU
PH5  proposer ablation: G[H+T], G[H+C+T]

python src/robustness/robustness.py 2025-12-01 2026-11-30 --deltas=0 --jobs=4
-> results/robust/d{delta}/metrics.csv and preds/fold{k}_{model}_s{seed}.npy
"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
import run_experiments as R
from features import CexIndex, build_matrix, fit_proposer_encoding, apply_proposer_encoding

ROOT = R.ROOT
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
SEEDS = (0, 1, 2)


def lgb_fit(X, y, Xv, yv, leaves, mcs, seed, colsample=0.8):
    m = lgb.LGBMRegressor(objective="l1", n_estimators=3000, learning_rate=0.03, num_leaves=leaves,
                          min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=colsample,
                          verbose=-1, random_state=seed, n_jobs=R.NJOBS)
    m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, list(m.best_score_["valid_0"].values())[0]


def main(start, end, delta):
    tag = f"{start}_{end}"
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = R.folds(n); L0 = 1 + max(delta, 0) // 12
    own = cex.features(slots["t_start"].values)[R.SEQ_CEX].set_index(slots.index)
    yv = np.log(slots["value_eth"])
    S_raw = pd.concat([pd.DataFrame({"y": yv, "ymask": yv.isna().astype(float),
                                     "gas": slots.gas_used / slots.gas_limit, "ntx": np.log1p(slots.num_tx)}), own], axis=1)
    # flattened sequence: each per-slot input at positions s-L0-k, k=0..63 (exactly the GRU's window)
    Sv = S_raw.values.astype(np.float32); d = Sv.shape[1]
    flat = np.full((n, R.SEQ_LEN * d), np.nan, dtype=np.float32)
    for k in range(R.SEQ_LEN):
        sh = L0 + k
        flat[sh:, k * d:(k + 1) * d] = Sv[:-sh]
    X0 = build_matrix(slots, cex, delta)
    meta_orig = {m["fold"]: m for m in json.load(open(f"{RES}/d{delta}/run_meta.json"))}
    # --folds=2,3 runs only those folds into results/robust/d{delta}_f2-3 (to parallelise; merged afterwards)
    AF = [a for a in sys.argv if a.startswith("--folds=")]
    only = {int(x) for x in AF[0].split("=")[1].split(",")} if AF else None
    out = f"{RES}/robust/d{delta}" + (f"_f{'-'.join(map(str, sorted(only)))}" if only else "")
    os.makedirs(f"{out}/preds", exist_ok=True)
    # resume: keep folds that already have all 11 rows, drop partial ones and recompute them
    rows, done = [], set()
    if os.path.exists(f"{out}/metrics.csv"):
        old = pd.read_csv(f"{out}/metrics.csv")
        done = {k for k, g in old.groupby("fold") if len(g) == 11}
        rows = old[old.fold.isin(done)].to_dict("records")
    for k, (tr, va, te) in enumerate(F):
        if only is not None and k not in only:
            continue
        if k in done:
            print(f"delta {delta} fold {k}: already complete, skipped", flush=True)
            continue
        t0 = time.time()
        enc, cnt, mu = fit_proposer_encoding(X0.fee_recipient.iloc[tr], X0.y.iloc[tr])
        X = pd.concat([X0, apply_proposer_encoding(X0.fee_recipient, enc, cnt, mu)], axis=1)
        H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
        P = [] if "--noP" in sys.argv else ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]
        ok = X.y.notna().values & (np.arange(n) >= R.SEQ_LEN + L0)
        trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
        y = X.y.values; y_te = y[tem]
        np.save(f"{out}/preds/fold{k}_y.npy", y_te)

        def record(name, seed, p, extra=None):
            np.save(f"{out}/preds/fold{k}_{name}_s{seed}.npy", p.astype(np.float32))
            rows.append(dict(fold=k, delta=delta, model=name, seed=seed, n=len(tem),
                             mae=float(np.abs(p - y_te).mean()), **(extra or {})))
            pd.DataFrame(rows).to_csv(f"{out}/metrics.csv", index=False)

        # PH5 ablation (seed 0, full grid)
        for name, cols in [("G_H+T", H + T), ("G_H+C+T", H + C + T)]:
            m, info = R.fit_lgb(X, cols, trm, vam)
            record(name, 0, m.predict(X.loc[tem, cols]), {"leaves": info["leaves"], "mcs": info["mcs"]})
        # PH2b: G[H+C+P+T] across seeds, hyper-parameters as selected in the main run
        bi = meta_orig[k]["info"]["G_H+C+P+T"]
        cols = H + C + P + T
        for s in SEEDS:
            m, _ = lgb_fit(X.loc[trm, cols], y[trm], X.loc[vam, cols], y[vam], bi["leaves"], bi["mcs"], s)
            record("G_H+C+P+T", s, m.predict(X.loc[tem, cols]))
        # PH2a: G_flat = G[H+C+P+T] + flattened GRU inputs; grid with seed 0, then seeds 1,2 with that config
        A = lambda idx: np.hstack([X.loc[idx, cols].values.astype(np.float32), flat[idx]])
        Atr, Ava, Ate = A(trm), A(vam), A(tem)
        best = None
        for leaves, mcs in R.GRID:
            m, v = lgb_fit(Atr, y[trm], Ava, y[vam], leaves, mcs, 0, colsample=0.5)
            if best is None or v < best[0]: best = (v, m, leaves, mcs)
        record("G_flat", 0, best[1].predict(Ate), {"leaves": best[2], "mcs": best[3]})
        for s in SEEDS[1:]:
            m, _ = lgb_fit(Atr, y[trm], Ava, y[vam], best[2], best[3], s, colsample=0.5)
            record("G_flat", s, m.predict(Ate))
        del Atr, Ava, Ate
        # PH2b: GRU across seeds (seed 0 re-trained here for a like-for-like spread)
        Sm = S_raw.iloc[tr].mean(); Ss = S_raw.iloc[tr].std().replace(0, 1)
        S = ((S_raw - Sm) / Ss).fillna(0.0).values.astype(np.float32)
        Xs = R.Prep().fit(X.loc[trm, cols])(X[cols]); yall = np.nan_to_num(y).astype(np.float32)
        for s in SEEDS:
            R.SEED = s
            predict, info = R.train_nn(R.GRUNet(Xs.shape[1], S.shape[1]), Xs, yall, S, L0, trm, vam)
            record("N2_GRU", s, predict(tem), {"epochs": info["epochs"]})
        R.SEED = 0
        print(f"delta {delta} fold {k}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(max(1, R.NJOBS))
    main(sys.argv[1], sys.argv[2], R.RUN_DELTAS[0])
