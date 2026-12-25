"""PH16: validity gate (validation) and rule against G_flat (test, read once). python src/architecture/tf_summary.py [--gate-only]
-> results/noP/robust/d0_tf/summary.md"""
import os, sys, json
import numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from stats import block_bootstrap_ci
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TF = f"{ROOT}/results/noP/robust/d0_tf"; PH2 = f"{ROOT}/results/noP/robust/d0"
val = pd.read_csv(f"{TF}/val.csv"); chosen = json.load(open(f"{TF}/chosen.json"))
gru_val = {m["fold"]: m["info"]["N2_GRU_H+C+P+T"]["val_mae"] for m in json.load(open(f"{ROOT}/results/noP/d0/run_meta.json"))}
lines = ["# PH16: Transformer (Δ=0, senza P)\n", "## Validazione (griglia con seme 0)",
         val[val.seed == 0].pivot_table(index="fold", columns=["lr", "layers"], values="val_mae").round(4).to_string(), ""]
gate = {}
for k in range(4):
    if str(k) not in chosen: continue
    v = chosen[str(k)]["val_mae"]; gate[k] = v <= 1.01 * gru_val[k]
    lines.append(f"fold {k}: scelta lr={chosen[str(k)]['lr']} strati={chosen[str(k)]['layers']} val={v:.4f}  GRU val={gru_val[k]:.4f}  rapporto={v / gru_val[k]:.4f}  validità={'ok' if gate[k] else 'NO'}")
lines.append(f"validità superata in {sum(gate.values())}/{len(gate)} fold; epoche e secondi per addestramento: mediana {val.epochs.median():.0f}, {val.seconds.median():.0f} s")
if "--gate-only" in sys.argv or len(gate) < 4:
    print("\n".join(lines)); sys.exit()
rows = []
for k in range(4):
    y = np.load(f"{PH2}/preds/fold{k}_y.npy")
    mae = lambda name: np.array([np.abs(np.load(f"{d}/preds/fold{k}_{name}_s{s}.npy") - y).mean() for s in (0, 1, 2) for d in [TF if name == "TF" else PH2]])
    t, f, g = mae("TF"), mae("G_flat"), mae("N2_GRU")
    e_t = np.abs(np.load(f"{TF}/preds/fold{k}_TF_s0.npy") - y); e_f = np.abs(np.load(f"{PH2}/preds/fold{k}_G_flat_s0.npy") - y)
    lo, hi = block_bootstrap_ci(e_t - e_f)
    gap = f.mean() - t.mean(); thr = 2 * max(t.std(ddof=1), f.std(ddof=1))
    better = (gap > 0) and (gap > thr) and (hi < 0); worse = (gap < 0) and (-gap > thr) and (lo > 0)
    rows.append(dict(fold=k, TF=t.mean(), sd_TF=t.std(ddof=1), G_flat=f.mean(), sd_flat=f.std(ddof=1), GRU=g.mean(), sd_GRU=g.std(ddof=1),
                     tf_vs_flat=t.mean() / f.mean() - 1, ci_lo=lo, ci_hi=hi, better=better, worse=worse, tf_vs_gru=t.mean() / g.mean() - 1))
T = pd.DataFrame(rows); kb, kw = int(T.better.sum()), int(T.worse.sum())
verdict = "superiore" if kb >= 3 else "inferiore" if kw >= 3 else "indistinguibile"
lines += ["", "## Test (letto una volta)", T.round(4).to_string(index=False), f"\nmigliore in {kb}/4 fold, peggiore in {kw}/4 -> **{verdict}**",
          f"media sui 4 fold: TF {T.TF.mean():.4f}  G_flat {T.G_flat.mean():.4f}  GRU {T.GRU.mean():.4f}"]
T.to_csv(f"{TF}/summary.csv", index=False); open(f"{TF}/summary.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
