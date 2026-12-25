"""Feature construction with a strict information cutoff c = t_start - delta (seconds).

H  on-chain history of known slots j <= s - L0, L0 = 1 + max(delta, 0) // 12
C  Binance 1 s bars with close time < c (open second in [c - W, c - 1])
P  fee-recipient target encoding (fit on training rows only, see fit_proposer_encoding)
T  calendar
Imported by src/main/pilot.py and src/main/run_experiments.py.
"""
import numpy as np, pandas as pd

CEX_RV_WINDOWS = (12, 60, 300, 3600)
CEX_SHORT_WINDOWS = (12, 60)


def history_features(slots: pd.DataFrame, delta: int) -> pd.DataFrame:
    L0 = 1 + max(delta, 0) // 12
    y = np.log(slots["value_eth"])
    g = slots["gas_used"] / slots["gas_limit"]
    ntx = np.log1p(slots["num_tx"])
    f = pd.DataFrame(index=slots.index)
    for k in range(1, 5):
        f[f"h_lag{k}"] = y.shift(L0 + k - 1)
    for w in (8, 32, 64):
        r = y.rolling(w, min_periods=1)
        f[f"h_mean{w}"] = r.mean().shift(L0)
        f[f"h_med{w}"] = r.median().shift(L0)
        f[f"h_std{w}"] = r.std().shift(L0)
    f["h_max64"] = y.rolling(64, min_periods=1).max().shift(L0)
    f["h_miss64"] = y.isna().astype(float).rolling(64, min_periods=1).mean().shift(L0)
    f["h_gas_lag1"] = g.shift(L0)
    f["h_gas_mean32"] = g.rolling(32, min_periods=1).mean().shift(L0)
    f["h_ntx_lag1"] = ntx.shift(L0)
    f["h_ntx_mean32"] = ntx.rolling(32, min_periods=1).mean().shift(L0)
    # baselines
    f["b0_persist"] = y.ffill().shift(L0)
    f["b1_med32"] = f["h_med32"]
    return f


class CexIndex:
    def __init__(self, t0, close, vol, trades):
        self.t0 = int(t0)
        lp = np.log(close)
        r = np.diff(lp, prepend=lp[0])          # r[i]: return from second i-1 to i (bar i close)
        r = np.nan_to_num(r, nan=0.0)           # seconds before the first bar: no information, not NaN-propagating
        self.lp = lp
        self.cs_r2 = np.concatenate([[0.0], np.cumsum(r ** 2)])
        self.cs_vol = np.concatenate([[0.0], np.cumsum(vol)])
        self.cs_tr = np.concatenate([[0.0], np.cumsum(trades)])
        ar = pd.Series(np.abs(r))
        self.rmax = {w: ar.rolling(w, min_periods=1).max().values for w in CEX_SHORT_WINDOWS}

    def features(self, cut_ts: np.ndarray) -> pd.DataFrame:
        idx = cut_ts.astype(np.int64) - self.t0         # bars used: positions idx-W .. idx-1
        assert (idx - 1 + self.t0 < cut_ts).all(), "leakage: bar closing at or after cutoff"
        assert (idx - max(CEX_RV_WINDOWS) - 1 >= 0).all(), "insufficient CEX burn-in"
        f = {}
        for w in CEX_RV_WINDOWS:
            f[f"c_logrv{w}"] = np.log(self.cs_r2[idx] - self.cs_r2[idx - w] + 1e-12)
        for w in CEX_SHORT_WINDOWS:
            f[f"c_absret{w}"] = np.abs(self.lp[idx - 1] - self.lp[idx - 1 - w])
            f[f"c_maxjump{w}"] = self.rmax[w][idx - 1]
            f[f"c_logvol{w}"] = np.log1p(self.cs_vol[idx] - self.cs_vol[idx - w])
            f[f"c_logtrades{w}"] = np.log1p(self.cs_tr[idx] - self.cs_tr[idx - w])
        return pd.DataFrame(f)


def calendar_features(t_start: pd.Series) -> pd.DataFrame:
    ts = pd.to_datetime(t_start, unit="s", utc=True)
    h = ts.dt.hour + ts.dt.minute / 60
    return pd.DataFrame({"t_hsin": np.sin(2 * np.pi * h / 24), "t_hcos": np.cos(2 * np.pi * h / 24),
                         "t_dsin": np.sin(2 * np.pi * ts.dt.dayofweek / 7),
                         "t_dcos": np.cos(2 * np.pi * ts.dt.dayofweek / 7)}, index=t_start.index)


def fit_proposer_encoding(keys: pd.Series, y: pd.Series, m: float = 20.0):
    g = pd.DataFrame({"k": keys, "y": y}).dropna().groupby("k").y.agg(["mean", "count"])
    mu = y.mean()
    enc = (g["count"] * g["mean"] + m * mu) / (g["count"] + m)
    return enc, g["count"], mu


def apply_proposer_encoding(keys, enc, cnt, mu):
    return pd.DataFrame({"p_enc": keys.map(enc).fillna(mu).values,
                         "p_logn": np.log1p(keys.map(cnt).fillna(0).values)}, index=keys.index)


def build_matrix(slots: pd.DataFrame, cex: CexIndex, delta: int) -> pd.DataFrame:
    """All features except P (which must be fitted per fold). delta=-12 is the non-predictive oracle."""
    H = history_features(slots, delta)
    C = cex.features((slots["t_start"] - delta).values)
    C.index = slots.index
    T = calendar_features(slots["t_start"])
    X = pd.concat([H, C, T], axis=1)
    X["y"] = np.log(slots["value_eth"])
    X["slot"] = slots["slot"].values
    X["fee_recipient"] = slots["proposer_fee_recipient"].values
    return X
