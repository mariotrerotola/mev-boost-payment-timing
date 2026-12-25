"""PH16: Transformer encoder on the GRU's inputs, Δ=0, no P. Trains only the Transformer; G_flat and GRU come from PH2.
python src/architecture/transformer_d0.py 2025-12-01 2026-11-30 --noP --deltas=0 [--time]
-> results/noP/robust/d0_tf/{val.csv, chosen.json, preds/fold{k}_TF_s{seed}.npy}. Test error is NOT computed here.
--time: one epoch of one configuration on fold 0; prints seconds and validation MAE only, saves nothing."""
import sys, os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
import run_experiments as R
from features import CexIndex, build_matrix

ROOT = R.ROOT; OUT = f"{ROOT}/results/noP/robust/d0_tf"; PH2 = f"{ROOT}/results/noP/robust/d0"
GRID = [(1e-3, 1), (1e-3, 2), (3e-4, 1), (3e-4, 2)]   # (learning rate, layers), fixed in PH16
SEEDS = (0, 1, 2); TIME = "--time" in sys.argv


class TFNet(nn.Module):
    def __init__(self, d_static, d_seq, layers, d=64):
        super().__init__()
        self.proj = nn.Linear(d_seq, d); self.pos = nn.Parameter(torch.zeros(R.SEQ_LEN, d)); nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, 4, dim_feedforward=128, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d_static + d, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, xs, seq):
        h = self.norm(self.enc(self.proj(seq) + self.pos))[:, -1]     # last position = most recent slot (s - L0)
        return self.head(torch.cat([xs, h], -1)).squeeze(-1)


def main(start, end):
    assert R.NOP and R.RUN_DELTAS == (0,), "run with --noP --deltas=0"
    tag = f"{start}_{end}"; delta = 0; L0 = 1
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_{tag}.parquet")
    z = np.load(f"{ROOT}/data/proc/cex_{tag}.npz"); cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"])
    n = len(slots); F = R.folds(n)
    own = cex.features(slots["t_start"].values)[R.SEQ_CEX].set_index(slots.index)
    yv = np.log(slots["value_eth"])
    S_raw = pd.concat([pd.DataFrame({"y": yv, "ymask": yv.isna().astype(float),
                                     "gas": slots.gas_used / slots.gas_limit, "ntx": np.log1p(slots.num_tx)}), own], axis=1)
    X = build_matrix(slots, cex, delta)
    H = [c for c in X if c.startswith("h_")]; C = [c for c in X if c.startswith("c_")]; T = [c for c in X if c.startswith("t_")]
    cols = H + C + T
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    rows = pd.read_csv(f"{OUT}/val.csv").to_dict("records") if os.path.exists(f"{OUT}/val.csv") and not TIME else []
    chosen = json.load(open(f"{OUT}/chosen.json")) if os.path.exists(f"{OUT}/chosen.json") and not TIME else {}
    print(f"device {R.DEV}, static {len(cols)}, seq {S_raw.shape[1]}", flush=True)
    for k, (tr, va, te) in enumerate(F):
        ok = X.y.notna().values & (np.arange(n) >= R.SEQ_LEN + L0)
        trm, vam, tem = tr[ok[tr]], va[ok[va]], te[ok[te]]
        y = X.y.values
        assert np.allclose(y[tem], np.load(f"{PH2}/preds/fold{k}_y.npy")), "test rows differ from PH2"
        Sm = S_raw.iloc[tr].mean(); Ss = S_raw.iloc[tr].std().replace(0, 1)
        S = ((S_raw - Sm) / Ss).fillna(0.0).values.astype(np.float32)
        Xs = R.Prep().fit(X.loc[trm, cols])(X[cols]); yall = np.nan_to_num(y).astype(np.float32)

        def train(lr, layers, seed, max_epochs=30):
            R.SEED = seed; torch.manual_seed(seed)              # seed before building the net
            t0 = time.time()
            predict, info = R.train_nn(TFNet(Xs.shape[1], S.shape[1], layers), Xs, yall, S, L0, trm, vam, max_epochs=max_epochs, lr=lr)
            return predict, info, time.time() - t0

        if TIME:
            _, info, sec = train(1e-3, 2, 0, max_epochs=1)
            print(f"fold 0, 1 epoch, 2 layers: {sec:.0f} s, validation MAE {info['val_mae']:.4f} (train rows {len(trm)})", flush=True); return
        done = {(r["fold"], r["lr"], r["layers"], r["seed"]) for r in rows}
        def run(lr, layers, seed):
            if (k, lr, layers, seed) in done: return None
            predict, info, sec = train(lr, layers, seed)
            np.save(f"{OUT}/preds/fold{k}_TF_lr{lr}_L{layers}_s{seed}.npy", predict(tem).astype(np.float32))
            rows.append(dict(fold=k, lr=lr, layers=layers, seed=seed, epochs=info["epochs"], val_mae=info["val_mae"], seconds=round(sec)))
            pd.DataFrame(rows).to_csv(f"{OUT}/val.csv", index=False)
            print(f"fold {k} lr {lr} layers {layers} seed {seed}: {info['epochs']} epochs, val {info['val_mae']:.4f}, {sec:.0f} s", flush=True)
        for lr, layers in GRID: run(lr, layers, 0)
        g = pd.DataFrame(rows); g = g[(g.fold == k) & (g.seed == 0)].sort_values("val_mae").iloc[0]
        chosen[str(k)] = dict(lr=float(g.lr), layers=int(g.layers), val_mae=float(g.val_mae))
        json.dump(chosen, open(f"{OUT}/chosen.json", "w"), indent=1)
        for s in SEEDS[1:]: run(float(g.lr), int(g.layers), s)
        for s in SEEDS:   # canonical names for the summary; a copy, no test error computed
            np.save(f"{OUT}/preds/fold{k}_TF_s{s}.npy", np.load(f"{OUT}/preds/fold{k}_TF_lr{float(g.lr)}_L{int(g.layers)}_s{s}.npy"))
        print(f"fold {k} chosen {chosen[str(k)]}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(max(1, R.NJOBS)); main(sys.argv[1], sys.argv[2])
