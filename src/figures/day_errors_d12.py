"""Daily absolute-error sums at 12 s on the 112 days, so that the notebook can draw Figure 1 without the forecasts.
python src/figures/day_errors_d12.py -> results/noP/robust/gain_d12_days.csv"""
import os, glob, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = pd.read_parquet(f"{R}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start"]).set_index("slot").t_start
E = pd.read_parquet(f"{R}/results/noP/robust/ph31/errors.parquet", columns=["slot", "delta"])
P = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/results/noP/d12/preds/fold*_d12.parquet"))]).set_index("slot")
P = P[P.index.isin(E[E.delta == 0].slot)]
d = ((P["G_H+P+T"] - P.y).abs() - (P["G_H+C+P+T"] - P.y).abs()).dropna()
G = d.groupby(pd.to_datetime(S.reindex(d.index), unit="s").dt.date.values).agg(["sum", "size"])
G = G[G["size"] > 1000]; assert len(G) == 112
G.rename_axis("day").rename(columns={"sum": "error_reduction_sum", "size": "slots"}).to_csv(f"{R}/results/noP/robust/gain_d12_days.csv"); print(len(G), "days")
