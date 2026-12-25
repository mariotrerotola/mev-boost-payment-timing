"""PH33: highest Ultra Sound bid by slot and cutoff, from the public Relayscan archive (read in memory; the raw files are not saved).
python src/acquisition/relayscan_us.py [processes] -> data/proc/bids_us/<day>.parquet"""
import os, sys, io, glob, time, zipfile, datetime as dt, urllib.request
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as cp
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{ROOT}/data/proc/bids_us"; os.makedirs(OUT, exist_ok=True)
GENESIS = 1606824023; TAUS = (-4, -2, 0, 2); US = "relay.ultrasound.money"
BASE = "https://bidarchive.relayscan.io/ethereum/mainnet"
MISSING = {"2025-12-01", "2025-12-02", "2026-05-09", "2026-05-10", "2026-05-11"}
SEEN = {dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat() for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")}


def fetch(day):
    r = urllib.request.Request(f"{BASE}/{day[:7]}/{day}_top.csv.zip", headers={"User-Agent": "research-client/1.0"})
    return urllib.request.urlopen(r, timeout=120).read()


def rows(raw, extra=()):
    """Ultra Sound rows of its own stream: slot, time from slot start (ms), value (ETH) and any extra column."""
    z = zipfile.ZipFile(io.BytesIO(raw)); cols = ["source_type", "timestamp_ms", "slot", "value", "relay", *extra]; out = []
    types = {"source_type": pa.int64(), "timestamp_ms": pa.int64(), "slot": pa.int64(), "value": pa.float64(), "relay": pa.string(), **{c: pa.string() for c in extra}}
    with z.open(z.namelist()[0]) as f:
        for b in pc.open_csv(pa.PythonFile(f, mode="r"), read_options=pc.ReadOptions(block_size=1 << 26), convert_options=pc.ConvertOptions(include_columns=cols, column_types=types)):
            out.append(b.filter(cp.and_(cp.equal(b.column("relay"), US), cp.equal(b.column("source_type"), 2))).select(["slot", "timestamp_ms", "value", *extra]))
    T = pa.Table.from_batches(out).to_pandas(); T["t"] = T.timestamp_ms - 1000 * (GENESIS + 12 * T.slot); T["value"] /= 1e18; return T


def day_table(raw):
    T = rows(raw); D = pd.DataFrame({f"us_{x}": T[T.t <= 1000 * x].groupby("slot").value.max() for x in TAUS}); D["n"] = T.groupby("slot").size().reindex(D.index); return D


def run(day):
    out = f"{OUT}/{day}.parquet"; t = time.time()
    if os.path.exists(out): return day, 0, 0.0
    for att in range(6):
        try: raw = fetch(day); D = day_table(raw); break
        except Exception as e: err = f"{type(e).__name__} {str(e)[:100]}"; time.sleep(4 * (att + 1))
    else: return day, -1, err
    D.to_parquet(out + ".part"); os.replace(out + ".part", out); return day, len(raw), time.time() - t


if __name__ == "__main__":
    a, b = dt.date(2025, 12, 1), dt.date(2026, 10, 10); days = [(a + dt.timedelta(k)).isoformat() for k in range((b - a).days + 1)]
    days = [d for d in days if d not in MISSING | SEEN]; t0 = time.time(); n = tot = 0
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for f in as_completed([ex.submit(run, d) for d in days]):
            d, s, w = f.result(); n += 1; tot += max(s, 0)
            if s < 0: print("FAIL", d, w, flush=True)
            elif n % 10 == 0: print(f"{n}/{len(days)} {d} {tot/1e9:.1f} GB {tot/1e6/(time.time()-t0):.1f} MB/s {time.time()-t0:.0f} s", flush=True)
    print("fine", n, f"{tot/1e9:.1f} GB {time.time()-t0:.0f} s", flush=True)
