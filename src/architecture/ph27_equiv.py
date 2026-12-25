"""PH27: equivalence (TOST, margin 2% of MAE) of GRU / Transformer vs LightGBM with the same 64 lags. -> results/noP/robust/ph27_equiv.csv"""
import os, glob, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/noP/robust"; rows = []
def err(d, k, m, y): 
    fs = sorted(glob.glob(f"{d}/fold{k}_{m}_s*.npy")); assert len(fs) == 3, (d, k, m, fs)
    return np.mean([np.abs(np.load(f).ravel() - y) for f in fs], axis=0)
for D in (0, 12, 60):
    for k in range(4):
        p = f"{R}/d{D}/preds"; y = np.load(f"{p}/fold{k}_y.npy").ravel(); g = err(p, k, "G_flat", y); C = {"GRU": err(p, k, "N2_GRU", y)}
        if D == 0:
            q = f"{R}/d0_tf/preds"; m = sorted({os.path.basename(f).split("_s")[0].split("_", 1)[1] for f in glob.glob(f"{q}/fold{k}_*_s*.npy")}); print(m) if k == 0 else None
            C["TF"] = err(q, k, [x for x in m if "TF" in x.upper() or "TRANS" in x.upper()][0], y)
        for n, e in C.items():
            B = len(y) // 300; a, b = e[:B * 300].reshape(B, 300).sum(1), g[:B * 300].reshape(B, 300).sum(1); i = np.random.default_rng(0).integers(0, B, (1000, B))
            r = a[i].sum(1) / b[i].sum(1) - 1; lo, hi = np.percentile(r, [2.5, 97.5])
            rows.append(dict(delta=D, model=n, fold=k, mae=e.mean(), lgb=g.mean(), diff=e.mean() / g.mean() - 1, lo=lo, hi=hi, equiv=(lo > -.02) & (hi < .02)))
T = pd.DataFrame(rows); T.to_csv(f"{R}/ph27_equiv.csv", index=False); print(T.round(4).to_string()); print(T.groupby(["model", "delta"]).equiv.sum())
