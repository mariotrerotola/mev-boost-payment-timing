"""Walk-forward experiments as preregistered in PREREGISTRATION.md.

python src/main/run_experiments.py 2025-12-01 2026-11-30 [--quick]
Writes results/metrics.csv, results/comparisons.csv, results/run_meta.json, results/preds/fold{k}_d{delta}.parquet
"""
import sys, os, time, json
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import average_precision_score
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from features import CexIndex, build_matrix, fit_proposer_encoding, apply_proposer_encoding
from stats import block_bootstrap_ci, diebold_mariano

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPD = 7200
TRAIN_D, VAL_D, TEST_D, STEP_D = 90, 14, 30, 60
DELTAS_FORECAST = (0, 12, 60)
DELTAS_ORACLE = (-4, -12)          # diagnostics only (G models), not forecasts
SEQ_LEN = 64
SEQ_CEX = ["c_logrv12", "c_absret12", "c_maxjump12", "c_logrv60"]
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED = 0
QUICK = "--quick" in sys.argv     # smoke test: 1 fold, small grids, 1 epoch
ARGD = [a for a in sys.argv if a.startswith("--deltas=")]
RUN_DELTAS = tuple(int(x) for x in ARGD[0].split("=")[1].split(",")) if ARGD else None
NOP = "--noP" in sys.argv      # PH12: P empty, outputs under results/noP
NJOBS = int(([a for a in sys.argv if a.startswith("--jobs=")] or ["--jobs=12"])[0].split("=")[1])


def folds(n):
    out, a = [], 0
    while (a + TRAIN_D + VAL_D + TEST_D) * SPD <= n and len(out) < 4:
        tr = np.arange(a * SPD, (a + TRAIN_D) * SPD)
        va = np.arange((a + TRAIN_D) * SPD, (a + TRAIN_D + VAL_D) * SPD)
        te = np.arange((a + TRAIN_D + VAL_D) * SPD, (a + TRAIN_D + VAL_D + TEST_D) * SPD)
        out.append((tr, va, te)); a += STEP_D
    return out[:1] if QUICK else out


# ---------------- gradient boosting ----------------
GRID = [(15, 100), (63, 100), (15, 1000), (63, 1000)]


def fit_lgb(X, cols, tr, va, objective="l1", alpha=None, grid=None):
    best = None
    for leaves, mcs in (grid or (GRID[:1] if QUICK else GRID)):
        p = dict(objective=objective, n_estimators=200 if QUICK else 3000, learning_rate=0.03, num_leaves=leaves,
                 min_child_samples=mcs, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 verbose=-1, random_state=SEED, n_jobs=NJOBS)
        if alpha is not None: p["alpha"] = alpha
        m = lgb.LGBMRegressor(**p)
        m.fit(X.loc[tr, cols], X.y[tr], eval_set=[(X.loc[va, cols], X.y[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        s = list(m.best_score_["valid_0"].values())[0]
        if best is None or s < best[0]:
            best = (s, m, dict(leaves=leaves, mcs=mcs, it=int(m.best_iteration_), val=float(s)))
    return best[1], best[2]


# ---------------- neural networks ----------------
class Prep:
    """Median imputation + missing indicators + standardisation, fitted on training rows only."""
    def fit(self, X):
        self.med = X.median(); Z = X.fillna(self.med)
        self.miss = [c for c in X if X[c].isna().any()]
        self.mu = Z.mean(); self.sd = Z.std().replace(0, 1.0); return self

    def __call__(self, X):
        Z = (X.fillna(self.med) - self.mu) / self.sd
        M = X[self.miss].isna().astype(np.float32).values
        return np.hstack([Z.values.astype(np.float32), M])


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 128), nn.ReLU(),
                               nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, xs, seq=None):
        return self.f(xs).squeeze(-1)


class GRUNet(nn.Module):
    def __init__(self, d_static, d_seq, h=64):
        super().__init__()
        self.gru = nn.GRU(d_seq, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d_static + h, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, xs, seq):
        _, hN = self.gru(seq)
        return self.head(torch.cat([xs, hN[-1]], -1)).squeeze(-1)


def train_nn(model, Xs, y, S, L0, tr_i, va_i, max_epochs=30, patience=3, bs=1024, lr=1e-3):
    """Xs: static matrix (all slots), S: per-slot sequence matrix (all slots) or None. Row index = slot position."""
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    model = model.to(DEV)
    Xs_t = torch.tensor(Xs, device=DEV); y_t = torch.tensor(y, dtype=torch.float32, device=DEV)
    S_t = torch.tensor(S, device=DEV) if S is not None else None
    off = torch.arange(SEQ_LEN - 1, -1, -1, device=DEV) + L0   # history positions s-L0-63 .. s-L0

    def batch(ii):
        ii_t = torch.as_tensor(ii, device=DEV)
        seq = S_t[ii_t[:, None] - off[None, :]] if S_t is not None else None
        return Xs_t[ii_t], seq, y_t[ii_t]

    def predict(ii):
        model.eval(); out = []
        with torch.no_grad():
            for k in range(0, len(ii), 8192):
                xs, seq, _ = batch(ii[k:k + 8192]); out.append(model(xs, seq).cpu().numpy())
        return np.concatenate(out)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(1 if QUICK else max_epochs):
        model.train(); perm = rng.permutation(tr_i)
        for k in range(0, len(perm), bs):
            xs, seq, yy = batch(perm[k:k + bs])
            loss = (model(xs, seq) - yy).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = float(np.abs(predict(va_i) - y[va_i]).mean())
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    return predict, dict(epochs=ep + 1, val_mae=best)


# ---------------- main ----------------
def main(start, end):
    tag = f"{start}_{end}"
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = folds(n)
    print(f"slots {n}, folds {len(F)}, device {DEV}, quick={QUICK}", flush=True)
    # per-slot sequence inputs; CEX aggregates at each slot's own start t_j. For history positions
    # j <= s - L0 these windows end at t_j <= t_s - 12*L0 < t_s - delta, so no leakage.
    own = cex.features(slots["t_start"].values)[SEQ_CEX].set_index(slots.index)
    yv = np.log(slots["value_eth"])
    S_raw = pd.concat([pd.DataFrame({"y": yv, "ymask": yv.isna().astype(float),
                                     "gas": slots.gas_used / slots.gas_limit, "ntx": np.log1p(slots.num_tx)}), own], axis=1)
    out_dir = f"{ROOT}/results" + ("_quick" if QUICK else "") + ("/noP" if NOP else "") + (f"/d{'_'.join(map(str, RUN_DELTAS))}" if RUN_DELTAS else "")
    os.makedirs(f"{out_dir}/preds", exist_ok=True)
    metrics, comps, meta = [], [], []
    for delta in (RUN_DELTAS or DELTAS_FORECAST + DELTAS_ORACLE):
        L0 = 1 + max(delta, 0) // 12
        X0 = build_matrix(slots, cex, delta)
        for k, (tr, va, te) in enumerate(F):
            t0 = time.time()
            enc, cnt, mu = fit_proposer_encoding(X0.fee_recipient.iloc[tr], X0.y.iloc[tr])
            X = pd.concat([X0, apply_proposer_encoding(X0.fee_recipient, enc, cnt, mu)], axis=1)
            H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]
            P = [] if NOP else ["p_enc", "p_logn"]; T = [c for c in X if c.startswith("t_")]
            ok = X.y.notna().values & (np.arange(n) >= SEQ_LEN + L0)
            trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
            y_te = X.y.values[tem]
            pred = {"B0_persist": X.b0_persist.values[tem], "B1_med32": X.b1_med32.values[tem]}
            har = ["h_lag1", "h_mean8", "h_mean64"]
            sub = np.random.default_rng(SEED).choice(trm, size=min(100_000, len(trm)), replace=False)
            sub = sub[X.loc[sub, har].notna().all(1).values]
            qr = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X.loc[sub, har], X.y[sub])
            pred["B2_HAR"] = qr.predict(X.loc[tem, har].fillna(X.loc[trm, har].median()))
            info = {}
            m0, info["G_H+P+T"] = fit_lgb(X, H + P + T, trm, vam)
            pred["G_H+P+T"] = m0.predict(X.loc[tem, H + P + T])
            m1, info["G_H+C+P+T"] = fit_lgb(X, H + C + P + T, trm, vam)
            pred["G_H+C+P+T"] = m1.predict(X.loc[tem, H + C + P + T])
            if delta in DELTAS_FORECAST:
                g = [(info["G_H+C+P+T"]["leaves"], info["G_H+C+P+T"]["mcs"])]
                for q in (0.1, 0.9):
                    mq, _ = fit_lgb(X, H + C + P + T, trm, vam, objective="quantile", alpha=q, grid=g)
                    pred[f"Gq{q}"] = mq.predict(X.loc[tem, H + C + P + T])
                Sm = S_raw.iloc[tr].mean(); Ss = S_raw.iloc[tr].std().replace(0, 1)
                S = ((S_raw - Sm) / Ss).fillna(0.0).values.astype(np.float32)
                yall = np.nan_to_num(X.y.values).astype(np.float32)
                for name, cols, seq in [("N1_MLP_H+P+T", H + P + T, False), ("N1_MLP_H+C+P+T", H + C + P + T, False),
                                        ("N2_GRU_H+C+P+T", H + C + P + T, True)]:
                    Xs = Prep().fit(X.loc[trm, cols])(X[cols])
                    net = GRUNet(Xs.shape[1], S.shape[1]) if seq else MLP(Xs.shape[1])
                    predict, info[name] = train_nn(net, Xs, yall, S if seq else None, L0, trm, vam)
                    pred[name] = predict(tem)
            thr = np.quantile(X.y.values[trm], 0.95)
            for m, p in pred.items():
                if m.startswith("Gq"): continue
                metrics.append(dict(fold=k, delta=delta, model=m, n=len(tem), mae=float(np.abs(p - y_te).mean()),
                                    auc_pr=float(average_precision_score(y_te > thr, p)),
                                    base_rate=float((y_te > thr).mean())))
            if delta in DELTAS_FORECAST:
                for q in (0.1, 0.9):
                    e = y_te - pred[f"Gq{q}"]
                    metrics.append(dict(fold=k, delta=delta, model=f"Gq{q}", n=len(tem),
                                        pinball=float(np.mean(np.maximum(q * e, (q - 1) * e))),
                                        coverage=float(np.mean(y_te <= pred[f"Gq{q}"]))))
            pairs = [("G_H+C+P+T", "G_H+P+T"), ("G_H+P+T", "B1_med32"), ("G_H+C+P+T", "B1_med32")]
            if delta in DELTAS_FORECAST:
                pairs += [("N2_GRU_H+C+P+T", "G_H+C+P+T"), ("N1_MLP_H+C+P+T", "G_H+C+P+T"),
                          ("N1_MLP_H+C+P+T", "N1_MLP_H+P+T")]
            for a, b in pairs:
                ea, eb = np.abs(pred[a] - y_te), np.abs(pred[b] - y_te)
                lo, hi = block_bootstrap_ci(ea - eb, block=300, reps=1000, seed=SEED)
                dm, p = diebold_mariano(ea, eb, lag=300)
                comps.append(dict(fold=k, delta=delta, model=a, ref=b, mae=float(ea.mean()), mae_ref=float(eb.mean()),
                                  rel_reduction=float(1 - ea.mean() / eb.mean()), diff_ci_lo=lo, diff_ci_hi=hi,
                                  dm_stat=dm, dm_p=p))
            pd.DataFrame({"slot": X.slot.values[tem], "y": y_te, **pred}).to_parquet(
                f"{out_dir}/preds/fold{k}_d{delta}.parquet")
            meta.append(dict(fold=k, delta=delta, n_train=len(trm), n_val=len(vam), n_test=len(tem),
                             test_first_slot=int(X.slot.values[te[0]]), test_last_slot=int(X.slot.values[te[-1]]),
                             info=info, seconds=round(time.time() - t0, 1)))
            pd.DataFrame(metrics).to_csv(f"{out_dir}/metrics.csv", index=False)
            pd.DataFrame(comps).to_csv(f"{out_dir}/comparisons.csv", index=False)
            with open(f"{out_dir}/run_meta.json", "w") as f: json.dump(meta, f, indent=1, default=str)
            print(f"delta {delta} fold {k}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(max(1, NJOBS))
    main(sys.argv[1], sys.argv[2])
