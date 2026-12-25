"""PH33 A: is the Ultra Sound clock in the Relayscan archive aligned with the other relays in Xatu? Same block hash, first time at each side.
python src/checks/ph33_timing.py -> results/noP/robust/ph33/timing.csv"""
import os, sys, glob, datetime as dt, numpy as np, pandas as pd, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]; from relayscan_us import ROOT, fetch, rows
OUT = f"{ROOT}/results/noP/robust/ph33"; os.makedirs(OUT, exist_ok=True); C = ["slot", "relay_name", "block_hash", "timestamp_ms"]
LOCAL = {dt.date(*map(int, os.path.basename(f)[:-8].split("-"))).isoformat(): f for f in glob.glob(f"{ROOT}/data/raw/xatu_bids/*.parquet")}
REMOTE = ["2026-01-10", "2026-02-20", "2026-12-04", "2026-12-11", "2026-12-18"]


def xatu(day):
    if day in LOCAL: p = pq.ParquetFile(LOCAL[day]); g = [p.num_row_groups * i // 6 for i in (1, 3, 5)]; T = [p.read_row_group(i, columns=C) for i in g]
    else:
        import fsspec
        d = dt.date.fromisoformat(day); u = f"https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace/{d.year}/{d.month}/{d.day}.parquet"
        with fsspec.open(u, block_size=1 << 20, cache_type="none") as f: p = pq.ParquetFile(f, pre_buffer=True); T = [p.read_row_group(p.num_row_groups // 2, columns=C)]
    X = pd.concat([t.to_pandas() for t in T]); X["relay_name"] = X.relay_name.str.decode("utf8"); X["block_hash"] = X.block_hash.str.decode("utf8"); return X


def one(day):
    X = xatu(day); U = rows(fetch(day), ("block_hash",)); U = U[U.slot.isin(X.slot.unique())].groupby("block_hash").timestamp_ms.min(); X["us"] = X.relay_name.str.contains("ltra"); out = []
    for lab, G in [("altri relay", X[~X.us]), ("stesso relay", X[X.us])] + [(n, g) for n, g in X[~X.us].groupby("relay_name")]:
        if not len(G): continue
        t = G.groupby("block_hash").timestamp_ms.min().astype("int64"); d = (U - t).dropna()
        if len(d) < 50: continue
        q = np.percentile(d, [5, 25, 50, 75, 95]); out.append(dict(day=day, confronto=lab, slot=G.slot.nunique(), coppie=len(d), p5=q[0], p25=q[1], mediana=q[2], p75=q[3], p95=q[4], anticipo500=(d < -500).mean()))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: R = [r for o in ex.map(one, sorted(LOCAL) + REMOTE) for r in o]
    T = pd.DataFrame(R); T.to_csv(f"{OUT}/timing.csv", index=False); print(T[T.confronto.isin(["altri relay", "stesso relay"])].round(3).to_string()); print(T[~T.confronto.isin(["altri relay", "stesso relay"])].groupby("confronto")[["coppie", "mediana", "p5", "p95"]].median().round(1).to_string())
    a, s = T[T.confronto == "altri relay"], T[T.confronto == "stesso relay"]
    ok = (a.mediana.abs() <= 100).all() and (a.anticipo500 < .05).all() and (s.mediana.abs() <= 20).all() and a.day.nunique() == 13 and s.day.nunique() == 3; print("REGOLA A:", "PASSA" if ok else "NON PASSA", a.day.nunique(), "giorni,", s.day.nunique(), "di dicembre con lo stesso relay")
