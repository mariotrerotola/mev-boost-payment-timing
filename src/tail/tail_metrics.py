"""Exploratory PH9 (PREREGISTRATION.md): conditional tail metrics at delta=0 from predictions on disk.

python src/tail/tail_metrics.py -> results/robust/tail_metrics_d0.csv, tail_coverage_d0.csv
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = ROOT + "/results" + ("/noP" if "--noP" in sys.argv else "")   # PH12
MODELS = ["B1_med32", "G_H+P+T", "G_H+C+P+T", "Gq0.9"]


def pinball(y, q, a=0.9):
    e = y - q
    return float(np.mean(np.maximum(a * e, (a - 1) * e)))


def main():
    slots = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "value_eth"])
    ylog = np.log(slots.value_eth)
    slots["rq90"] = ylog.rolling(7200, min_periods=1000).quantile(0.9).shift(1)   # rolling 0.9 quantile, lagged one slot
    rows, cov = [], []
    for k in range(4):
        P = pd.read_parquet(f"{RES}/d0/preds/fold{k}_d0.parquet").merge(slots[["slot", "rq90"]], on="slot").sort_values("slot")
        y = P.y.values; v = np.exp(y); n = len(P); tot = v.sum()
        r = dict(fold=k, n=n, pin_lgb=pinball(y, P["Gq0.9"].values), pin_roll=pinball(y, P.rq90.values),
                 cov_lgb=float((y <= P["Gq0.9"].values).mean()), cov_roll=float((y <= P.rq90.values).mean()))
        r["pin_gain"] = 1 - r["pin_lgb"] / r["pin_roll"]
        dec = pd.qcut(P["Gq0.9"].rank(method="first"), 10, labels=False)
        for d in range(10):
            m = (dec == d).values
            cov.append(dict(fold=k, decile=d, coverage=float((y[m] <= P["Gq0.9"].values[m]).mean()), n=int(m.sum())))
        top1 = v >= np.quantile(v, 0.99)
        r["oracle_share5"] = float(np.sort(v)[::-1][: int(0.05 * n)].sum() / tot)
        r["oracle_share1"] = float(np.sort(v)[::-1][: int(0.01 * n)].sum() / tot)
        for m in MODELS:
            o = np.argsort(-P[m].values, kind="stable")
            for f in (0.05, 0.01):
                idx = o[: int(f * n)]
                r[f"share{int(f*100)}_{m}"] = float(v[idx].sum() / tot)
                r[f"recall_top1_in{int(f*100)}_{m}"] = float(top1[idx].sum() / top1.sum())
        rows.append(r)
    R = pd.DataFrame(rows); C = pd.DataFrame(cov)
    R.to_csv(f"{RES}/robust/tail_metrics_d0.csv", index=False); C.to_csv(f"{RES}/robust/tail_coverage_d0.csv", index=False)
    pd.set_option("display.width", 250)
    print(R[["fold", "n", "pin_lgb", "pin_roll", "pin_gain", "cov_lgb", "cov_roll", "oracle_share5", "oracle_share1"]].round(4).to_string(index=False))
    print(C.pivot(index="decile", columns="fold", values="coverage").round(3).to_string())
    for f in (5, 1):
        print(f"share of value in top {f}% predicted:"); print(R[["fold"] + [f"share{f}_{m}" for m in MODELS]].round(3).to_string(index=False))
        print(f"recall of realised top 1% within top {f}% predicted:"); print(R[["fold"] + [f"recall_top1_in{f}_{m}" for m in MODELS]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
