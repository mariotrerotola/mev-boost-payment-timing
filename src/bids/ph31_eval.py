"""PH31 evaluation, rules (i)-(iii) of PREREGISTRATION.md. -> results/noP/robust/ph31/{folds.csv,report.md}"""
import os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); O = f"{R}/results/noP/robust/ph31"
D = pd.read_parquet(f"{O}/errors.parquet"); D = D[D.groupby(["delta", "day"]).slot.transform("size") > 1000]
def bs(G, cols):
    g = G.groupby("day")[cols].sum(); n = G.groupby("day").size().values; i = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
    return g.values, g.values[i].sum(1), n.sum(), n[i].sum(1)
def gain(G, a, b):
    v, s, n, m = bs(G, [a, b]); d = (s[:, 1] - s[:, 0]) / m; t = v.sum(0)
    return dict(g=1 - t[0] / t[1], lo=np.percentile(1 - s[:, 0] / s[:, 1], 2.5), hi=np.percentile(1 - s[:, 0] / s[:, 1], 97.5), mae_base=t[1] / n, abs=(t[1] - t[0]) / n, abs_lo=np.percentile(d, 2.5), abs_hi=np.percentile(d, 97.5))
rows = []; L = ["# PH31", f"giorni {D.day.nunique()}; copertura offerte " + str(D.groupby("delta").bid.mean().round(4).to_dict())]
for d in (4, 2, 0):
    A = "+A" if d else ""
    for lab, a, b in (("senza B, vecchie", "HT+C", "HT"), ("senza B", f"HT+C{A}", "HT"), ("con B, vecchie", "HT+C+B", "HT+B"), ("con B", f"HT+C{A}+B", "HT+B"), ("B dato HT", "HT+B", "HT")):
        for k in [0, 1, 2, 3, "all"]:
            G = D[D.delta == d]; G = G if k == "all" else G[G.fold == k]; rows.append(dict(delta=d, test=lab, fold=k) | gain(G, a, b))
T = pd.DataFrame(rows); T.to_csv(f"{O}/folds.csv", index=False)
for (d, lab), G in T[T.fold != "all"].groupby(["delta", "test"], sort=False): L.append(f"{d} s, {lab}: k={((G.g >= .02) & (G.lo > 0)).sum()}/4  " + " ".join(f"{100*x:.2f}" for x in G.g))
for d in (4, 2, 0):
    A = "+A" if d else ""; c = ["HT", f"HT+C{A}", "HT+B", f"HT+C{A}+B"]; v, s, n, m = bs(D[D.delta == d], c); f = lambda z: (1 - z[..., 1] / z[..., 0], 1 - z[..., 3] / z[..., 2])
    g0, g1 = f(v.sum(0)); b0, b1 = f(s); q = lambda z: np.percentile(z, [2.5, 97.5]).round(4)
    L.append(f"(iii) {d} s: senza {g0:.4f}, con {g1:.4f}, quota {g1/g0:.3f} {q(b1/b0)}, differenza {g0-g1:.4f} {q(b0-b1)}; MAE {dict(zip(c, (v.sum(0)/n).round(4)))}")
L.append(T[T.fold == "all"].round(4).to_string()); open(f"{O}/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
