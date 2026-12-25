"""PH26: declared payment (relay data API) against the payment on chain, simple random sample of 3000 delivered slots.
python src/checks/onchain_check.py fetch  -> data/proc/onchain_sample.parquet   (resumable)
python src/checks/onchain_check.py report -> results/noP/robust/onchain_check.md"""
import os, sys, time, json, threading, itertools, numpy as np, pandas as pd, httpx
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{ROOT}/data/proc/onchain_sample.parquet"
RPC = {"eth_getBlockByHash": ["https://ethereum-rpc.publicnode.com", "https://ethereum.public.blockpi.network/v1/rpc/public", "https://cloudflare-eth.com"],
       "eth_getBalance": ["https://eth-mainnet.public.blastapi.io", "https://rpc.mevblocker.io"]}   # both checked on a known historical balance
cyc = itertools.count(1); H = httpx.Client(timeout=30)
S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet"); S = S[S.value_eth.notna()]
P = S.sample(3000, random_state=0).sort_values("slot")


def rpc(method, params):
    err = None
    for a in range(8):
        u = RPC[method][next(cyc) % len(RPC[method])]
        try:
            j = H.post(u, json=dict(jsonrpc="2.0", id=1, method=method, params=params)).json()
            if j.get("result") is not None: return j["result"]
            err = f"{u} {j.get('error')}"
        except Exception as e: err = f"{u} {type(e).__name__}"
        time.sleep(1 + 2 * a)
    raise RuntimeError(f"{method} {err}")


def one(r):
    try:
        b = rpc("eth_getBlockByHash", [r.block_hash, True]); fr = r.proposer_fee_recipient.lower(); n = int(b["number"], 16)
        d = int(rpc("eth_getBalance", [fr, hex(n)]), 16) - int(rpc("eth_getBalance", [fr, hex(n - 1)]), 16)
        wd = sum(int(w["amount"], 16) for w in b.get("withdrawals", []) if w["address"].lower() == fr) * 10 ** 9
        tx = b["transactions"]; last = tx[-1] if tx else None
        is_last = bool(last and (last["to"] or "").lower() == fr)
        return dict(slot=r.slot, declared=r.value_eth, block=n, miner_is_fr=b["miner"].lower() == fr, last_to_fr=is_last, last_from_miner=bool(last and last["from"].lower() == b["miner"].lower()),
                    last_value=int(last["value"], 16) / 1e18 if is_last else np.nan, bal=(d - wd) / 1e18, n_to_fr=sum((t["to"] or "").lower() == fr for t in tx),
                    n_from_fr=sum(t["from"].lower() == fr for t in tx), n_relays=r.n_relays)
    except Exception as e:
        return dict(slot=r.slot, error=str(e)[:200])


if sys.argv[1] == "fetch":
    done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["slot", "error"])
    good = done[done.get("error").isna()] if len(done) else done; Q = P[~P.slot.isin(good.slot)]; rows = []
    with ThreadPoolExecutor(4) as ex:
        for i, x in enumerate(ex.map(one, list(Q.itertuples()))):
            rows.append(x)
            if i % 200 == 199 or i == len(Q) - 1:
                D = pd.concat([good, pd.DataFrame(rows)], ignore_index=True)
                if "error" not in D: D["error"] = None
                D.to_parquet(OUT); print(i + 1, "errori", int(D.error.notna().sum()), flush=True)

if sys.argv[1] == "report":
    D = pd.read_parquet(OUT); bad = D.error.notna(); L = [f"# PH26\n\nslot {len(D)}, letti {(~bad).sum()}, errori {bad.sum()}"]; D = D[~bad].copy()
    D["direct"] = D.last_to_fr.astype(bool); D["chain"] = np.where(D.direct, D.last_value, D.bal); d = D.declared.astype(float)
    D["rel"] = D.chain / d - 1; D["abs"] = D.chain - d; n = len(D)
    def wil(k):
        p, z = k / n, 1.96; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return f"{k}/{n} = {100 * p:.2f}% [{100 * (c - h):.2f}, {100 * (c + h):.2f}]"
    L += [f"diretto (ultima transazione al proponente): {D.direct.mean():.4f}; costruttore = fee recipient {D.miner_is_fr.astype(bool).mean():.4f}"]
    for lab, m in (("> 1 gwei", D["abs"].abs() > 1e-9), ("> 0.1%", D.rel.abs() > 1e-3), ("> 1%", D.rel.abs() > 1e-2)):
        G = D[m]; L.append(f"discordanti {lab}: {wil(int(m.sum()))}; scarto mediano sui discordanti {G.rel.median():.5f} rel, {G['abs'].median():.6f} ETH; on-chain minore {(G.rel < 0).sum()}, maggiore {(G.rel > 0).sum()}; diretti {G.direct.sum()}")
    ll = np.abs(np.log(D.chain.where(D.chain > 0)) - np.log(d)); L.append(f"tutti: scarto mediano rel {D.rel.median():.2e}, |rel| mediano {D.rel.abs().median():.2e}, |log| mediano {ll.median():.2e}, medio {ll.mean():.5f}; on-chain <= 0: {(D.chain <= 0).sum()}")
    c = D[D.direct]; r = c.bal / c.last_value - 1; L.append(f"controllo saldo sui diretti: |scarto| > 0.1% in {(r.abs() > 1e-3).sum()}/{len(c)}, di cui con altre transazioni da/verso l'indirizzo {((r.abs() > 1e-3) & ((c.n_to_fr > 1) | (c.n_from_fr > 0))).sum()}")
    pd_ = pd.concat([pd.read_parquet(f"{ROOT}/data/raw/xatu_pd/{x}.parquet", columns=["slot", "relay_name"]) for x in sorted(set(pd.to_datetime(1606824023 + 12 * D.slot, unit="s").dt.strftime("%Y-%m-%d")))]).drop_duplicates()
    pd_["relay_name"] = pd_.relay_name.map(lambda b: b.decode() if isinstance(b, bytes) else b); J = pd_.merge(D[["slot", "rel"]], on="slot"); J["disc"] = J.rel.abs() > 1e-3
    L.append("\nper relay (uno slot conta per ogni relay che lo dichiara), quota > 0.1%:\n" + J.groupby("relay_name").disc.agg(["size", "sum", "mean"]).round(4).to_string())
    M = D[D.rel.abs() > 1e-3].sort_values("rel"); L.append("\ndiscordanti > 0.1%:\n" + M[["slot", "declared", "chain", "rel", "direct", "miner_is_fr", "last_from_miner", "n_to_fr", "n_from_fr"]].to_string())
    s = "\n".join(L); open(f"{ROOT}/results/noP/robust/onchain_check.md", "w").write(s + "\n"); print(s[:9000])
