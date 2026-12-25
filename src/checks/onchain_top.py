"""PH29: the 200 largest declared payments against the chain. -> results/noP/robust/onchain_top200.csv"""
import sys; sys.argv = ["onchain_check.py", "none"]
import onchain_check as O, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
T = O.S.nlargest(200, "value_eth"); print("quota sul totale", round(T.value_eth.sum() / O.S.value_eth.sum(), 4), "minimo", round(T.value_eth.min(), 1), flush=True)
def f(r):
    x = O.one(r)
    if x.get("error"): return x
    try:
        l = O.rpc("eth_getBlockByHash", [r.block_hash, True])["transactions"][-1]; x["tail_value"] = int(l["value"], 16) / 1e18; x["tail_to"] = l["to"]
    except Exception as e: x["error"] = str(e)[:200]
    return x
with ThreadPoolExecutor(6) as ex: D = pd.DataFrame(list(ex.map(f, list(T.itertuples()))))
if "error" not in D: D["error"] = None
D["declared"] = T.value_eth.values; c = lambda v: (v / D.declared - 1).abs() <= 1e-3
D["ok_last"] = c(D.tail_value) & ((D.last_to_fr == True) | D.tail_to.fillna("").str.lower().str.startswith("0xfeeeeee4")); D["ok_bal"] = c(D.bal); D["ok"] = D.ok_last | D.ok_bal
D.to_csv(f"{O.ROOT}/results/noP/robust/onchain_top200.csv", index=False)
print("letti", D.error.isna().sum(), "ok", D.ok.sum(), "ultima tx", D.ok_last.sum(), "saldo", D.ok_bal.sum(), "ETH non confermati", round(D.declared[~D.ok].sum(), 1)); print(D[~D.ok].drop(columns=["n_relays"]).to_string())
