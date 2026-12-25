"""PH28: gain of exchange prices (H+C+T vs H+T, LightGBM) at 60, 12, 4, 2, 0 s on the same slots of the 112 days. -> results/noP/robust/ph28_horizons.csv"""
import os, glob, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); N = f"{R}/results/noP"
S = pd.read_parquet(f"{R}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start", "value_eth"]); day = pd.to_datetime(S.t_start, unit="s").dt.strftime("%Y-%m-%d"); day.index = S.slot
E = pd.read_parquet(f"{N}/robust/ph25/errors.parquet"); out = []
import sys; sys.path[:0] = [e.path for e in os.scandir(f"{R}/src") if e.is_dir()]; import run_experiments as RE
SEEN = [f"{int(a):04d}-{int(b):02d}-{int(c):02d}" for a, b, c in (os.path.basename(f)[:-8].split("-") for f in glob.glob(f"{R}/data/raw/xatu_bids/*.parquet"))]
ok = S.value_eth.notna().values & (np.arange(len(S)) >= RE.SEQ_LEN + 1) & ~day.isin(SEEN).values
for k, (_, _, te) in enumerate(RE.folds(len(S))):
    te = te[ok[te]]; sl = S.slot.values[te]; D = pd.DataFrame(index=sl)
    for t in (4, 2):
        e = E[(E.tau == -t) & (E.fold == k)]; assert len(e) == len(sl) and (e.day.values == day.values[te]).all(); D[f"a{t}"], D[f"b{t}"] = e["HT"].values, e["HT+C"].values
    for d in (0, 12, 60):
        p = pd.read_parquet(f"{N}/d{d}/preds/fold{k}_d{d}.parquet").set_index("slot"); y = p["y"]
        D[f"a{d}"], D[f"b{d}"] = (p["G_H+P+T"] - y).abs().reindex(sl), (p["G_H+C+P+T"] - y).abs().reindex(sl)
    D["day"] = day.values[te]; D["fold"] = k; out.append(D)
D = pd.concat(out); n0 = len(D); D = D.dropna(); D = D[D.day.map(D.day.value_counts()) > 1000]; print("slot", n0, len(D), "giorni", D.day.nunique()); rows = []
for d in (60, 12, 4, 2, 0):
    for k in [0, 1, 2, 3, "all"]:
        G = D if k == "all" else D[D.fold == k]; g = G.groupby("day")[[f"a{d}", f"b{d}"]].sum().values; i = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
        lo, hi = np.percentile(1 - g[i, 1].sum(1) / g[i, 0].sum(1), [2.5, 97.5]); rows.append(dict(delta=d, fold=k, ht=G[f"a{d}"].mean(), htc=G[f"b{d}"].mean(), gain=1 - g[:, 1].sum() / g[:, 0].sum(), lo=lo, hi=hi))
T = pd.DataFrame(rows); T.to_csv(f"{N}/robust/ph28_horizons.csv", index=False); print(T.round(4).to_string())
