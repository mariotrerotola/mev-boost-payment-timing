"""PH33: how close is the highest bid rebuilt with the archive (other relays from Xatu, Ultra Sound from Relayscan) to the complete one (all relays from Xatu)?
Four December days on which Xatu has Ultra Sound, a few row groups each. python src/checks/ph33_level.py -> results/noP/robust/ph33/level.csv"""
import os, sys, datetime as dt, numpy as np, pandas as pd, pyarrow.parquet as pq, fsspec
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]; from relayscan_us import ROOT, GENESIS, fetch, rows
DAYS = ["2026-12-11", "2026-12-14", "2026-12-18", "2026-12-20"]; G = 5; C = ["slot", "relay_name", "value", "timestamp_ms"]


def group(a):
    day, q = a; d = dt.date.fromisoformat(day); u = f"https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace/{d.year}/{d.month}/{d.day}.parquet"
    with fsspec.open(u, block_size=1 << 20, cache_type="none") as f: p = pq.ParquetFile(f, pre_buffer=True); T = p.read_row_group(p.num_row_groups * (2 * q + 1) // (2 * G), columns=C).combine_chunks()
    v = T.column("value").chunk(0); raw = np.frombuffer(v.buffers()[1], np.uint8).reshape(-1, 32)[v.offset:v.offset + len(v), :16].copy().view("<u8")
    X = pd.DataFrame(dict(slot=T.column("slot").to_numpy().astype(int), v=(raw[:, 0].astype(float) + raw[:, 1].astype(float) * 2.0 ** 64) / 1e18, t=T.column("timestamp_ms").to_numpy().astype(np.int64)))
    X["t"] -= 1000 * (GENESIS + 12 * X.slot); X["us"] = [b"ltra" in (x if isinstance(x, bytes) else str(x).encode()) for x in T.column("relay_name").to_pylist()]
    s = X.slot; X = X[(s > s.min()) & (s < s.max())]; R = [pd.DataFrame({"us": X[X.us & (X.t <= 1000 * c)].groupby("slot").v.max(), "altri": X[~X.us & (X.t <= 1000 * c)].groupby("slot").v.max()}).assign(tau=c) for c in (-4, -2, 0)]
    return pd.concat(R).reset_index().assign(day=day)


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as ex: XG = list(ex.map(group, [(d, q) for d in DAYS for q in range(G)])); AR = dict(zip(DAYS, ex.map(lambda d: rows(fetch(d)), DAYS)))
    X = pd.concat(XG).groupby(["day", "tau", "slot"]).max().reset_index()
    X["arch"] = np.concatenate([AR[d][AR[d].t <= 1000 * c].groupby("slot").value.max().reindex(g.slot).values for (d, c), g in X.groupby(["day", "tau"], sort=False)]) if False else np.nan
    for (d, c), g in X.groupby(["day", "tau"]): X.loc[g.index, "arch"] = AR[d][AR[d].t <= 1000 * c].groupby("slot").value.max().reindex(g.slot).values
    X["full"], X["rebuilt"] = np.fmax(X.us, X.altri), np.fmax(X.arch, X.altri); X.to_csv(f"{ROOT}/results/noP/robust/ph33/level.csv", index=False)
    for c, g in X.groupby("tau"):
        g = g.dropna(subset=["full", "rebuilt"]); r, o, u = np.log(g.rebuilt / g.full), np.log(g.altri / g.full).dropna(), np.log(g.arch / g.us).dropna()
        print(f"{c:+d} s: {len(g)} slot | ricostruita/completa: mediana {np.exp(r.median()):.4f}, entro 1% {(np.abs(r) < .01).mean():.3f}, media |log| {np.abs(r).mean():.4f} | senza Ultra Sound/completa: mediana {np.exp(o.median()):.4f}, entro 1% {(np.abs(o) < .01).mean():.3f}, media |log| {np.abs(o).mean():.4f} | solo Ultra Sound, archivio/Xatu: mediana {np.exp(u.median()):.4f}, entro 1% {(np.abs(u) < .01).mean():.3f}")
