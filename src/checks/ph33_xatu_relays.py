"""PH33: on which days does the Xatu bid table contain Ultra Sound? Read from the Parquet footers (largest relay name in each row group), no bid is read.
python src/checks/ph33_xatu_relays.py -> results/noP/robust/ph33/xatu_relays.csv"""
import os, sys, datetime as dt, pandas as pd, fsspec, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]; from relayscan_us import ROOT
BASE = "https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace"
def one(d):
    for att in range(4):
        try:
            with fsspec.open(f"{BASE}/{d.year}/{d.month}/{d.day}.parquet", block_size=1 << 20, cache_type="bytes") as f: m = pq.ParquetFile(f).metadata
            j = [m.row_group(0).column(i).path_in_schema for i in range(m.num_columns)].index("relay_name"); S = [m.row_group(g).column(j).statistics for g in range(m.num_row_groups)]
            mx = [s.max if s is not None and s.has_min_max else None for s in S]; mx = [x.decode() if isinstance(x, bytes) else x for x in mx]
            return dict(day=d.isoformat(), rows=m.num_rows, groups=len(S), no_stat=sum(x is None for x in mx), ultra=sum(x is not None and x >= "Ultra" for x in mx), max_names="|".join(sorted({x for x in mx if x})))
        except Exception as e: err = f"{type(e).__name__} {str(e)[:80]}"
    return dict(day=d.isoformat(), rows=-1, groups=0, no_stat=0, ultra=-1, max_names=err)
a = dt.date(2025, 12, 1); days = [a + dt.timedelta(k) for k in range(314)] + [dt.date(2026, 12, k) for k in (4, 11, 14)]
with ThreadPoolExecutor(12) as ex: T = pd.DataFrame(ex.map(one, days))
T.to_csv(f"{ROOT}/results/noP/robust/ph33/xatu_relays.csv", index=False); X = T[T.day <= "2026-10-10"]
print("giorni", len(X), "letti", (X.rows > 0).sum(), "| gruppi senza statistica", X.no_stat.sum(), "| giorni con Ultra Sound", (X.ultra > 0).sum(), X[X.ultra > 0].day.tolist()[:10]); print(X.max_names.value_counts().head(8).to_string()); print(T[T.day > "2026-10-10"].to_string())
