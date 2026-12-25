"""PH20: DEX pool prices from Xatu canonical_execution_logs, and the CEX-DEX gap D per slot.

Extraction (streams one 1000-block chunk at a time, keeps only the per-block pool prices, deletes the raw file):
    python src/acquisition/dex.py fetch 23914000 26531000 [workers]   -> data/proc/dex_prices/<chunk>.parquet + manifest.csv
Helpers imported by src/exchange/ph20_stage1.py:
    slot_block(end)       slot -> block_number of the delivered payload (same (slot, block_hash) as slots_*.parquet)
    pool_logprice(b0, b1) log ETH price after each block b in [b0, b1], carried forward over blocks without swaps
    dex_gap(...)          D_s = |log P_CEX(last 1 s bar before cutoff) - log P_pool(after block b_s - 1)|
"""
import os, sys, glob, subprocess, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{ROOT}/data/proc/dex_prices"; TMP = f"{ROOT}/data/raw/xatu_logs_tmp"
URL = "https://data.ethpandaops.io/xatu/mainnet/databases/default/canonical_execution_logs/1000/{}.parquet"
SWAP3 = b"0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"     # Uniswap v3 Swap
POOLS = {"usdt": "0x11b815efb8f581194ae79006d24e0d814b7697f6",   # WETH/USDT 0.05%: token0 WETH(18), token1 USDT(6)
         "usdc": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"}   # USDC/WETH 0.05%: token0 USDC(6), token1 WETH(18)


def _price(data_hex, pool):
    """ETH price in the stablecoin from the sqrtPriceX96 word (3rd 32-byte word of the Swap data)."""
    sq = int(data_hex[2 + 128:2 + 192], 16) / 2 ** 96
    return sq * sq * 1e12 if pool == "usdt" else 1e12 / (sq * sq)


def extract(f):
    T = pq.read_table(f, columns=["block_number", "log_index", "address", "topic0", "data"])
    b = T["block_number"].to_numpy()
    T = T.filter(pc.equal(T["topic0"], pa.scalar(SWAP3, type=T.schema.field("topic0").type)))
    addr = pc.utf8_lower(pc.cast(T["address"], "string"))
    out = []
    for name, a in POOLS.items():
        S = T.filter(pc.equal(addr, a)).select(["block_number", "log_index", "data"]).to_pandas()
        if len(S) == 0: continue
        n = S.groupby("block_number").size()
        S = S.sort_values(["block_number", "log_index"]).groupby("block_number").tail(1)
        p = S.data.map(lambda d: _price(d.decode() if isinstance(d, bytes) else d, name)).values
        out.append(pd.DataFrame({f"p_{name}": p, f"n_{name}": n.loc[S.block_number.values].values},
                                index=pd.Index(S.block_number.values, name="block_number")))
    P = pd.concat(out, axis=1) if out else pd.DataFrame(index=pd.Index([], name="block_number"))
    return P, int(b.min()), int(b.max()), int(len(np.unique(b)))


def fetch_one(chunk):
    out = f"{OUT}/{chunk}.parquet"
    if os.path.exists(out): return None
    f = f"{TMP}/{chunk}.parquet"
    for attempt in range(3):
        r = subprocess.run(["curl", "-sf", "-m", "600", "-o", f, URL.format(chunk)])
        if r.returncode == 0: break
        time.sleep(5)
    else:
        return dict(chunk=chunk, status="download_failed")
    try:
        try:
            P, b0, b1, nb = extract(f)
        except Exception as e:
            return dict(chunk=chunk, status=f"extract_failed: {type(e).__name__}", mb=round(os.path.getsize(f) / 1e6, 1))
        P.reset_index().to_parquet(out + ".part"); os.replace(out + ".part", out)
        return dict(chunk=chunk, status="ok", bmin=b0, bmax=b1, blocks=nb,
                    swap_blocks_usdt=int(P["p_usdt"].notna().sum()) if "p_usdt" in P else 0,
                    swap_blocks_usdc=int(P["p_usdc"].notna().sum()) if "p_usdc" in P else 0,
                    mb=round(os.path.getsize(f) / 1e6, 1))
    finally:
        if os.path.exists(f): os.remove(f)


def fetch(c0, c1, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    chunks = list(range(int(c0), int(c1) + 1, 1000)); man = f"{OUT}/manifest.csv"; t = time.time()
    with ThreadPoolExecutor(int(workers)) as ex:
        for i, r in enumerate(ex.map(fetch_one, chunks)):
            if r is None: continue
            pd.DataFrame([r]).to_csv(man, mode="a", header=not os.path.exists(man), index=False)
            if i % 50 == 0 or r["status"] != "ok":
                print(i, len(chunks), r, f"{time.time() - t:.0f}s", flush=True)
    print("done", len(chunks), f"{time.time() - t:.0f}s", flush=True)


def slot_block(end="2026-11-30"):
    """slot -> block_number for each (slot, block_hash) delivered in the payload files up to `end`."""
    files = [f for f in sorted(glob.glob(f"{ROOT}/data/raw/xatu_pd/*.parquet")) if os.path.basename(f)[:10] <= end]
    M = pd.concat([pq.read_table(f, columns=["slot", "block_hash", "block_number"]).to_pandas().drop_duplicates()
                   for f in files], ignore_index=True)
    M["block_hash"] = M.block_hash.map(lambda x: x.decode() if isinstance(x, (bytes, bytearray)) else x)
    M = M.drop_duplicates(["slot", "block_hash"])
    assert M.groupby("block_hash").block_number.nunique().max() == 1, "one hash, two block numbers"
    return M.set_index(["slot", "block_hash"]).block_number


def pool_logprice(b0, b1, pool="usdt"):
    """log price after each block b0..b1 (carried forward); NaN before the first swap seen. Fails if a chunk is missing."""
    chunks = range(b0 // 1000 * 1000, b1 // 1000 * 1000 + 1, 1000)
    missing = [c for c in chunks if not os.path.exists(f"{OUT}/{c}.parquet")]
    assert not missing, f"{len(missing)} log chunks missing, first {missing[:3]}"
    P = pd.concat([pd.read_parquet(f"{OUT}/{c}.parquet") for c in chunks]).set_index("block_number")[f"p_{pool}"].dropna()
    s = pd.Series(np.nan, index=np.arange(b0, b1 + 1)); P = P[(P.index >= b0) & (P.index <= b1)]
    s.loc[P.index.values] = np.log(P.values)
    return s.ffill()


def dex_gap(S, lp_cex, t0, delta, pool="usdt", end="2026-11-30"):
    """D per row of the slots table S (NaN where the slot has no delivered payload)."""
    blk = slot_block(end)
    key = pd.MultiIndex.from_arrays([S.slot.values, S.block_hash.values])
    b = blk.reindex(key).values.astype(float)
    ok = np.isfinite(b)
    print(f"slots with payload {S.block_hash.notna().sum()}, matched to a block {ok.sum()}", flush=True)
    bb = b[ok].astype(np.int64)
    lpool = pool_logprice(int(bb.min()) - 1, int(bb.max()), pool)
    idx = (S.t_start.values - delta).astype(np.int64) - t0
    D = np.full(len(S), np.nan)
    D[ok] = np.abs(lp_cex[idx[ok] - 1] - lpool.loc[bb - 1].values)
    return D


RPC = ["https://eth.drpc.org", "https://rpc.flashbots.net"]


def rpc_chunk(chunk, step=100):
    """Same output as extract() for one 1000-block chunk, from eth_getLogs on a public RPC (for chunks empty on Xatu)."""
    import json
    rows = []
    for a in range(chunk, chunk + 1000, step):
        q = {"jsonrpc": "2.0", "id": 1, "method": "eth_getLogs", "params": [{"fromBlock": hex(a), "toBlock": hex(a + step - 1),
             "address": list(POOLS.values()), "topics": ["0x" + SWAP3[2:].decode()]}]}
        for attempt in range(10):
            try:
                out = subprocess.run(["curl", "-s", "-m", "60", "-X", "POST", RPC[attempt % 2], "-H", "Content-Type: application/json",
                                      "-d", json.dumps(q)], capture_output=True, text=True).stdout
                res = json.loads(out)["result"]; break
            except Exception:
                print("rpc retry", a, RPC[attempt % 2], out[:120] if "out" in dir() else "", flush=True); time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"rpc failed {a}")
        rows += [(int(l["blockNumber"], 16), int(l["logIndex"], 16), l["address"].lower(), l["data"]) for l in res]
    L = pd.DataFrame(rows, columns=["block_number", "log_index", "address", "data"]); out = []
    for name, adr in POOLS.items():
        S = L[L.address == adr]
        if len(S) == 0: continue
        n = S.groupby("block_number").size()
        S = S.sort_values(["block_number", "log_index"]).groupby("block_number").tail(1)
        out.append(pd.DataFrame({f"p_{name}": S.data.map(lambda d: _price(d, name)).values,
                                 f"n_{name}": n.loc[S.block_number.values].values},
                                index=pd.Index(S.block_number.values, name="block_number")))
    return pd.concat(out, axis=1)


def rpc_fill():
    """Fill every chunk whose last manifest status is not ok; write <chunk>.parquet and a manifest row with status ok_rpc."""
    man = f"{OUT}/manifest.csv"; M = pd.read_csv(man).drop_duplicates("chunk", keep="last").set_index("chunk")
    allc = [int(os.path.basename(f)[:-8]) for f in glob.glob(f"{OUT}/[0-9]*.parquet")] + list(M.index)
    redo = sorted(c for c in set(allc) if c not in M.index or not str(M.status[c]).startswith("ok")
                  or (M.status[c] == "ok" and M.blocks[c] < 990))
    print("chunks to fill from RPC (failed, incomplete on Xatu, or not in manifest):", len(redo), redo, flush=True)
    for c in redo:
        P = rpc_chunk(int(c)); P.reset_index().to_parquet(f"{OUT}/{c}.parquet")
        r = dict(chunk=c, status="ok_rpc", bmin=c, bmax=c + 999, blocks=1000,
                 swap_blocks_usdt=int(P["p_usdt"].notna().sum()), swap_blocks_usdc=int(P["p_usdc"].notna().sum()))
        pd.DataFrame([r]).to_csv(man, mode="a", header=False, index=False); print(r, flush=True)


if __name__ == "__main__" and sys.argv[1] == "fetch":
    fetch(*sys.argv[2:])
if __name__ == "__main__" and sys.argv[1] == "rpcfill":
    rpc_fill()
