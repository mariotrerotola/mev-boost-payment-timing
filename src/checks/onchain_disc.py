"""PH26, inspection of the discordant slots: is there a top-level transaction to the proposer's address worth the declared payment?
python src/checks/onchain_disc.py -> results/noP/robust/onchain_disc.csv"""
import os, sys; sys.argv = ["x", "none"]; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "onchain_check.py")).read().split('if sys.argv[1] == "fetch"')[0])
D = pd.read_parquet(OUT); D = D[D.error.isna()]; D["chain"] = np.where(D.last_to_fr.astype(bool), D.last_value, D.bal); M = D[(D.chain / D.declared.astype(float) - 1).abs() > 1e-3]; Sx = S.set_index("slot")
def look(s):
    r = Sx.loc[s]; b = rpc("eth_getBlockByHash", [r.block_hash, True]); fr = r.proposer_fee_recipient.lower(); tx = b["transactions"]; c = rpc_code(fr, b["number"])
    to = [(i - len(tx), int(t["value"], 16) / 1e18, t["from"].lower() == b["miner"].lower()) for i, t in enumerate(tx) if (t["to"] or "").lower() == fr]
    return dict(slot=s, fr=fr, contratto=c, n_tx=len(tx), dichiarato=r.value_eth, tx_verso_proponente=str([(i, round(v, 6), m) for i, v, m in to]), esatto=any(abs(v - r.value_eth) < 1e-9 for _, v, _ in to), ultimo_dest=(tx[-1]["to"] or "")[:12], ultimo_val=int(tx[-1]["value"], 16) / 1e18)
def rpc_code(a, n):
    for u in RPC["eth_getBalance"]:
        try: return len(H.post(u, json=dict(jsonrpc="2.0", id=1, method="eth_getCode", params=[a, n])).json()["result"]) > 2
        except Exception: pass
with ThreadPoolExecutor(4) as ex: R = pd.DataFrame(ex.map(look, M.slot.astype(int)))
R.to_csv(f"{ROOT}/results/noP/robust/onchain_disc.csv", index=False); print(R.drop(columns="fr").to_string()); print(R.fr.value_counts().to_string())
