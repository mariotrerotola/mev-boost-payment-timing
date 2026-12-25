"""PH14: download one day of mev_relay_bid_trace, summarise per slot with bids_check.per_day, delete the raw file.
python src/acquisition/bids_stream.py 2026-03-14   -> results/noP/robust/bids_days/2026-03-14.parquet
Days already in data/raw/xatu_bids (PH1 sample) are read there and kept."""
import os, sys, subprocess, datetime as dt
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]
from bids_check import per_day
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
day = dt.date.fromisoformat(sys.argv[1])
out = f"{ROOT}/results/noP/robust/bids_days/{day}.parquet"
if os.path.exists(out): sys.exit(0)
kept = f"{ROOT}/data/raw/xatu_bids/{day.year}-{day.month}-{day.day}.parquet"
if os.path.exists(kept):
    f, tmp = kept, False
else:
    os.makedirs(f"{ROOT}/data/raw/xatu_bids_tmp", exist_ok=True)
    f, tmp = f"{ROOT}/data/raw/xatu_bids_tmp/{day}.parquet", True
    url = f"https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace/{day.year}/{day.month}/{day.day}.parquet"
    r = subprocess.run(["curl", "-sf", "-m", "1800", "--retry", "3", "-o", f, url])
    if r.returncode != 0:
        print("FAIL", day, flush=True); sys.exit(1)
try:
    d = per_day(f)
    d["pre_fr"] = d.pre_fr.apply(lambda s: ",".join(sorted(s)) if isinstance(s, set) else None)
    d.to_parquet(out + ".part"); os.replace(out + ".part", out)
    print("done", day, len(d), flush=True)
finally:
    if tmp and os.path.exists(f): os.remove(f)
