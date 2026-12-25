"""Build the per-slot table (Xatu) and the per-second CEX arrays (Binance 1s klines).

python src/acquisition/build_data.py START_DAY END_DAY
-> data/proc/slots_START_END.parquet   one row per slot in range, value missing where no MEV-Boost payload
-> data/proc/cex_START_END.npz         arrays indexed by unix second (from t0): close, vol, trades
"""
import sys, os, datetime as dt
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENESIS = 1606824023  # beacon chain genesis time (slot 0)


def slot_of(ts):
    return (ts - GENESIS) // 12


def ts_of(day):
    return int(dt.datetime.fromisoformat(day + "T00:00:00+00:00").timestamp())


def days(start, end):
    d = dt.date.fromisoformat(start)
    while d <= dt.date.fromisoformat(end):
        yield d.isoformat()
        d += dt.timedelta(days=1)


def dec(x):
    return x.decode() if isinstance(x, (bytes, bytearray)) else x


def build_slots(start, end):
    cols = ["slot", "block_hash", "relay_name", "value", "gas_used", "gas_limit", "num_tx",
            "proposer_pubkey", "builder_pubkey", "proposer_fee_recipient"]
    parts = []
    for day in days(start, end):
        f = os.path.join(ROOT, "data/raw/xatu_pd", f"{day}.parquet")
        if not os.path.exists(f):
            print("missing xatu", day); continue
        d = pd.read_parquet(f, columns=cols)
        # Until 2025-12-17 about half of the Xatu rows carry an all-zero `value` (one scraper instance);
        # every slot also has a non-zero duplicate row, and non-zero duplicates always agree (checked).
        d = d[d["value"].map(lambda b: any(b) if isinstance(b, (bytes, bytearray)) else b != 0)]
        d = d.drop_duplicates(["slot", "block_hash", "relay_name"])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    for c in ["block_hash", "relay_name", "proposer_pubkey", "builder_pubkey", "proposer_fee_recipient"]:
        d[c] = d[c].map(dec)
    d["value_eth"] = d["value"].map(
        lambda b: int.from_bytes(b, "little") if isinstance(b, (bytes, bytearray)) else int(b)) / 1e18
    n_relays = d.groupby("slot").relay_name.nunique().rename("n_relays")
    conflicts = d.groupby("slot").block_hash.nunique()
    print("slots with >1 delivered hash:", int((conflicts > 1).sum()))
    d = d.sort_values("value_eth", ascending=False).drop_duplicates("slot")
    d = d.drop(columns=["value", "relay_name"]).set_index("slot").join(n_relays)
    lo, hi = slot_of(ts_of(start)), slot_of(ts_of(end) + 86400) - 1
    full = pd.DataFrame(index=pd.RangeIndex(lo, hi + 1, name="slot")).join(d)
    full["t_start"] = GENESIS + 12 * full.index.values
    full["multi_hash"] = full.index.isin(conflicts[conflicts > 1].index)
    print(f"slots {lo}..{hi}: {len(full)}, with payload {full.value_eth.notna().sum()} "
          f"({full.value_eth.notna().mean():.3f})")
    return full.reset_index()


def build_cex(start, end):
    t0 = ts_of(start) - 86400  # one day of burn-in for the 1 h windows
    n = ts_of(end) + 86400 - t0
    close = np.full(n, np.nan); vol = np.zeros(n); trades = np.zeros(n)
    d0 = (dt.date.fromisoformat(start) - dt.timedelta(days=1)).isoformat()
    for day in days(d0, end):
        f = os.path.join(ROOT, "data/raw/binance", f"ETHUSDT-1s-{day}.csv")
        if not os.path.exists(f):
            print("missing binance", day); continue
        k = pd.read_csv(f, header=None, usecols=[0, 4, 5, 8])
        ot = k[0].values
        ot = ot // 1_000_000 if ot.max() > 1e14 else ot // 1000  # microseconds (2025+) or milliseconds
        i = ot - t0
        ok = (i >= 0) & (i < n)
        close[i[ok]] = k[4].values[ok]; vol[i[ok]] = k[5].values[ok]; trades[i[ok]] = k[8].values[ok]
    print(f"cex seconds: {n}, with a bar {np.isfinite(close).mean():.4f}")
    close = pd.Series(close).ffill().values  # second without a bar: price unchanged, zero volume
    return t0, close, vol, trades


if __name__ == "__main__":
    start, end = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(ROOT, "data/proc"), exist_ok=True)
    tag = f"{start}_{end}"
    build_slots(start, end).to_parquet(os.path.join(ROOT, f"data/proc/slots_{tag}.parquet"))
    t0, c, v, tr = build_cex(start, end)
    np.savez_compressed(os.path.join(ROOT, f"data/proc/cex_{tag}.npz"), t0=t0, close=c, vol=v, trades=tr)
