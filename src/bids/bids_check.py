"""Post-hoc PH1 and PH6 on the 8-day bid-trace sample (data/raw/xatu_bids, days fixed in src/acquisition/download_bids.sh).

PH1  best bid received by the relays up to t_s + tau (tau in seconds) as a predictor of the delivered value,
     against and combined with the bid-free models of the main run (Δ=0 predictions, results/d0/preds).
     timestamp_ms is the relay receipt time: the bid baseline is therefore optimistic (an outside observer
     sees bids only when it polls the relay data API).
PH6  share of slots for which a bid received before t_s already carries the delivered proposer_fee_recipient.

python src/bids/bids_check.py -> results/robust/bids_ph1.csv, bids_ph6.csv, bids_summary.md
"""
import glob, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.linear_model import QuantileRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
GENESIS = 1606824023
TAUS = (-8, -4, -2, 0, 2)
dec = lambda x: x.decode() if isinstance(x, (bytes, bytearray)) else x


def _fixed(arr, width):
    """numpy view of a pyarrow fixed_size_binary array (rows x width bytes)."""
    arr = arr.combine_chunks() if hasattr(arr, "combine_chunks") else arr
    buf = np.frombuffer(arr.buffers()[1], dtype=np.uint8)
    return buf.reshape(-1, width)[arr.offset:arr.offset + len(arr)], arr.is_valid().to_numpy(zero_copy_only=False)


def per_day(f):
    """Streams the day's bids in row groups (90-145M rows/day). Duplicate rows from several scraper instances do not
    affect max/min or membership, so no de-duplication is needed."""
    pf = pq.ParquetFile(f)
    best = {tau: [] for tau in TAUS}; first, nb, pre = [], [], []
    for b in pf.iter_batches(batch_size=4_000_000, columns=["slot", "value", "timestamp_ms", "proposer_fee_recipient"]):
        raw, ok = _fixed(b.column("value"), 32)
        w = raw[:, :16].copy().view("<u8")                      # low 128 bits, little-endian
        v = (w[:, 0].astype(np.float64) + w[:, 1].astype(np.float64) * 2.0 ** 64) / 1e18
        slot = b.column("slot").to_numpy().astype(np.int64)
        rel = b.column("timestamp_ms").to_numpy() / 1000 - (GENESIS + 12 * slot)
        keep = ok & (v > 0)
        d = pd.DataFrame({"slot": slot[keep], "v": v[keep], "rel": rel[keep]})
        nb.append(d.groupby("slot").size()); first.append(d.groupby("slot").rel.min())
        for tau in TAUS:
            best[tau].append(d[d.rel <= tau].groupby("slot").v.max())
        fr, okf = _fixed(b.column("proposer_fee_recipient"), 42)
        m = keep & okf & (rel < 0)
        pre.append(pd.DataFrame({"slot": slot[m], "fr": fr[m].copy().view("S42").ravel()}).drop_duplicates())
    out = {"n_bids": pd.concat(nb).groupby(level=0).sum(), "first_bid_rel": pd.concat(first).groupby(level=0).min()}
    for tau in TAUS:
        out[f"best_{tau}"] = pd.concat(best[tau]).groupby(level=0).max()
    P = pd.concat(pre).drop_duplicates()
    P["fr"] = P.fr.str.decode("ascii").str.lower()
    out["pre_fr"] = P.groupby("slot").fr.agg(set)
    return pd.DataFrame(out)


def main():
    files = sorted(glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet"))
    B = []
    for f in files:
        B.append(per_day(f).assign(day=os.path.basename(f)[:-8])); print('done', f, flush=True)
    B = pd.concat(B)
    B.drop(columns="pre_fr").to_parquet(f"{RES}/robust/bids_slots.parquet")
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet",
                            columns=["slot", "value_eth", "proposer_fee_recipient"]).set_index("slot")
    B = B.join(slots, how="inner")
    # PH6
    has_pre = B.pre_fr.notna()
    match = B[has_pre].apply(lambda r: str(r.proposer_fee_recipient).lower() in r.pre_fr, axis=1)
    ph6 = dict(slots=len(B), slots_with_pre_bid=int(has_pre.sum()), share_fr_known_pre=float(match.mean()),
               median_first_bid_rel_s=float(B.first_bid_rel.median()),
               p10_first_bid_rel_s=float(B.first_bid_rel.quantile(0.1)))
    pd.DataFrame([ph6]).to_csv(f"{RES}/robust/bids_ph6.csv", index=False)
    # PH1: join with Δ=0 predictions of the main run
    P = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{RES}/d0/preds/fold*_d0.parquet")]).set_index("slot")
    D = B.join(P, how="inner")
    D = D[D.value_eth.notna()]
    rows = []
    for tau in TAUS:
        lb = np.log(D[f"best_{tau}"])
        okb = lb.notna()
        rows.append(dict(predictor=f"best_bid(t_s{tau:+d}s)", coverage=float(okb.mean()),
                         mae=float(np.abs(lb[okb] - D.y[okb]).mean()), n=int(okb.sum())))
    for m in ["B1_med32", "G_H+P+T", "G_H+C+P+T", "N2_GRU_H+C+P+T"]:
        rows.append(dict(predictor=m, coverage=1.0, mae=float(np.abs(D[m] - D.y).mean()), n=len(D)))
    # combinations, leave-one-day-out LAD on slots that have a bid at t_s
    E = D[D["best_0"].notna()].copy(); E["lb0"] = np.log(E["best_0"]); E["lbm4"] = np.log(E["best_-4"])
    combos = {"bid(t_s)": ["lb0"], "bid(t_s)+G_H+P+T": ["lb0", "G_H+P+T"], "bid(t_s)+G_H+C+P+T": ["lb0", "G_H+C+P+T"],
              "bid(t_s)+GRU": ["lb0", "N2_GRU_H+C+P+T"]}
    for m in ["G_H+P+T", "G_H+C+P+T", "N2_GRU_H+C+P+T"]:  # same rows as the combinations
        rows.append(dict(predictor=f"{m} [rows with bid at t_s]", coverage=float(len(E) / len(D)),
                         mae=float(np.abs(E[m] - E.y).mean()), n=len(E)))
    for name, cols in combos.items():
        err = []
        for d in E.day.unique():
            trn, tst = E[E.day != d], E[E.day == d]
            sub = trn.sample(min(len(trn), 20000), random_state=0)
            q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(sub[cols], sub.y)
            err.append(np.abs(q.predict(tst[cols]) - tst.y))
        e = np.concatenate(err)
        rows.append(dict(predictor=f"LODO-LAD[{name}]", coverage=float(len(E) / len(D)), mae=float(e.mean()), n=len(e)))
    # exploratory (added after seeing the tau=0 result): calibrated earlier bids, alone and with the GRU
    for tau in (-4, -2):
        Et = D[D[f"best_{tau}"].notna()].copy(); Et["lb"] = np.log(Et[f"best_{tau}"])
        for name, cols in {f"bid(t_s{tau:+d})": ["lb"], f"bid(t_s{tau:+d})+GRU": ["lb", "N2_GRU_H+C+P+T"]}.items():
            err = []
            for d in Et.day.unique():
                trn, tst = Et[Et.day != d], Et[Et.day == d]
                sub = trn.sample(min(len(trn), 20000), random_state=0)
                q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(sub[cols], sub.y)
                err.append(np.abs(q.predict(tst[cols]) - tst.y))
            e = np.concatenate(err)
            rows.append(dict(predictor=f"EXPLORATORY LODO-LAD[{name}]", coverage=float(len(Et) / len(D)), mae=float(e.mean()), n=len(e)))
        rows.append(dict(predictor=f"N2_GRU [rows with bid at t_s{tau:+d}]", coverage=float(len(Et) / len(D)),
                         mae=float(np.abs(Et["N2_GRU_H+C+P+T"] - Et.y).mean()), n=len(Et)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{RES}/robust/bids_ph1.csv", index=False)
    txt = ["# PH1 / PH6 (campione di 8 giorni, post-hoc)\n", "## PH6", str(ph6), "\n## PH1", R.round(4).to_string(index=False)]
    open(f"{RES}/robust/bids_summary.md", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
