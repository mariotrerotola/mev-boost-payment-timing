"""PH24/PH25: per slot, best bid ever received and best still-live bid at t_s + tau, one day of mev_relay_bid_trace.
Reads only 5 columns through HTTP range requests (local file if present in data/raw/xatu_bids).
python src/acquisition/bids_live.py 2026-03-14 [...]  -> data/proc/bids_live/<day>.parquet"""
import os, sys, time, datetime as dt
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{ROOT}/data/proc/bids_live"; os.makedirs(OUT, exist_ok=True)
GENESIS = 1606824023; TAUS = (-4, -2, 0, 2); COLS = ["slot", "relay_name", "builder_pubkey", "value", "timestamp_ms"]


def codes(col, table):
    d = col.dictionary_encode(); m = np.array([table.setdefault(x, len(table)) for x in d.dictionary.to_pylist()] or [0], dtype=np.int64)
    return m[d.indices.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)]


def last_live(k, t, v):
    """rows sorted by (key, time, value) -> last row of each key"""
    e = np.r_[k[1:] != k[:-1], True]; return k[e], t[e], v[e]


def day_table(pf):
    rel_c, bld_c = {}, {}; acc = {tau: [] for tau in TAUS}; ever = {tau: [] for tau in TAUS}
    for b in pf.iter_batches(batch_size=4_000_000, columns=COLS):
        a = b.column("value"); raw = np.frombuffer(a.buffers()[1], np.uint8).reshape(-1, 32)[a.offset:a.offset + len(a)]
        w = raw[:, :16].copy().view("<u8"); v = (w[:, 0].astype(float) + w[:, 1].astype(float) * 2.0 ** 64) / 1e18
        v[~a.is_valid().to_numpy(zero_copy_only=False)] = 0
        s = b.column("slot").to_numpy().astype(np.int64); t = b.column("timestamp_ms").to_numpy().astype(np.int64) - 1000 * (GENESIS + 12 * s)
        r, bl = codes(b.column("relay_name"), rel_c), codes(b.column("builder_pubkey"), bld_c)
        assert len(rel_c) < 64 and len(bld_c) < 65536
        ok = (v > 0) & (t <= 1000 * max(TAUS)); k = (s * 64 + r) * 65536 + bl; k, t, v = k[ok], t[ok], v[ok]
        o = np.lexsort((v, t, k)); k, t, v = k[o], t[o], v[o]
        for tau in TAUS:
            m = t <= 1000 * tau; km, tm, vm = k[m], t[m], v[m]
            if not len(km): continue
            acc[tau].append(np.rec.fromarrays(last_live(km, tm, vm), names="k,t,v"))
            sl = km // (64 * 65536); i = np.flatnonzero(np.r_[True, sl[1:] != sl[:-1]])
            ever[tau].append(pd.Series(np.maximum.reduceat(vm, i), index=sl[i]))
    out = {}
    for tau in TAUS:
        A = np.concatenate(acc[tau]); o = np.lexsort((A["v"], A["t"], A["k"])); k, _, v = last_live(A["k"][o], A["t"][o], A["v"][o])
        out[f"ever_{tau}"] = pd.concat(ever[tau]).groupby(level=0).max()
        out[f"live_{tau}"] = pd.Series(v).groupby(k // (64 * 65536)).max()
    D = pd.DataFrame(out); D.index.name = "slot"; return D


def run(day):
    out = f"{OUT}/{day}.parquet"
    if os.path.exists(out): return
    d = dt.date.fromisoformat(day); loc = f"{ROOT}/data/raw/xatu_bids/{d.year}-{d.month}-{d.day}.parquet"; t = time.time()
    for att in range(4):
        try:
            if os.path.exists(loc): D = day_table(pq.ParquetFile(loc))
            else:
                import fsspec
                url = f"https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace/{d.year}/{d.month}/{d.day}.parquet"
                with fsspec.open(url, block_size=1 << 20, cache_type="none") as f: D = day_table(pq.ParquetFile(f, pre_buffer=True))
            break
        except Exception as e:
            print("retry", day, att, type(e).__name__, str(e)[:120], flush=True); time.sleep(10 * (att + 1))
    else: print("FAIL", day, flush=True); return
    D.to_parquet(out + ".part"); os.replace(out + ".part", out); print("done", day, len(D), round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    for x in sys.argv[1:]: run(x)
