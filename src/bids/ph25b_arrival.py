"""PH25b: arrival time of each block at the Xatu nodes, four random test days. -> results/noP/robust/ph25/arrival.csv"""
import os, glob, pandas as pd, pyarrow.parquet as pq
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); rows = []
S = pd.read_parquet(f"{R}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth"]); V = S.set_index("slot").value_eth
for f in sorted(glob.glob(f"{R}/data/raw/xatu_arrival/*.parquet")):
    d = pq.read_table(f, columns=["slot", "propagation_slot_start_diff", "meta_client_name"]).to_pandas()
    n = d.meta_client_name.nunique(); g = d.groupby("slot").propagation_slot_start_diff.agg(["min", "median", "count"]) / [1000, 1000, 1]
    g = g[V.reindex(g.index).notna()]
    rows.append(dict(day=os.path.basename(f)[:-8], nodes=n, slots=len(g), first_med=g["min"].median(), med_med=g["median"].median(), med_p99=g["median"].quantile(.99), first_gt8=(g["min"] > 8).mean(), med_gt8=(g["median"] > 8).mean(), med_gt10=(g["median"] > 10).mean(), med_gt12=(g["median"] > 12).mean()))
T = pd.DataFrame(rows); T.to_csv(f"{R}/results/noP/robust/ph25/arrival.csv", index=False); print(T.round(5).T.to_string())
