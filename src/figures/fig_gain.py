"""Figure 1: gain from exchange data by horizon (PH28 at 12 s, PH33 at 4, 2, 0 s). Left: absolute, with and without the bids. Right: relative, by test window, without bids.
python src/figures/fig_gain.py [out.pdf] [folds.csv with the bids, default PH33, i.e. with Ultra Sound] -> paper/gain.pdf"""
import os, sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); out = sys.argv[1] if len(sys.argv) > 1 else f"{R}/paper/gain.pdf"
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}", "font.size": 9, "axes.linewidth": .5})
T = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else f"{R}/results/noP/robust/ph33/folds.csv"); H = pd.read_csv(f"{R}/results/noP/robust/ph28_horizons.csv").rename(columns={"gain": "g"}); H = H[H.delta == 12].copy()
S = pd.read_parquet(f"{R}/data/proc/slots_2025-12-01_2026-11-30.parquet", columns=["slot", "t_start"]).set_index("slot").t_start; E = pd.read_parquet(f"{R}/results/noP/robust/ph31/errors.parquet", columns=["slot", "delta"])
P = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/results/noP/d12/preds/fold*_d12.parquet"))]).set_index("slot"); P = P[P.index.isin(E[E.delta == 0].slot)]
d = ((P["G_H+P+T"] - P.y).abs() - (P["G_H+C+P+T"] - P.y).abs()).dropna(); G = d.groupby(pd.to_datetime(S.reindex(d.index), unit="s").dt.date.values).agg(["sum", "size"]); G = G[G["size"] > 1000].values
i = np.random.default_rng(0).integers(0, len(G), (2000, len(G))); b = G[i].sum(1); lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]); H["abs"], H["abs_lo"], H["abs_hi"] = G[:, 0].sum() / G[:, 1].sum(), lo, hi
C = ["delta", "fold", "g", "abs", "abs_lo", "abs_hi"]; T["fold"] = T.fold.astype(str); H["fold"] = H.fold.astype(str); h = H[H.fold == "all"]; assert len(G) == 112 and abs((h.ht - h.htc - h["abs"]).iloc[0]) < 2e-5
a = pd.concat([H[C], T[T.test == "senza B"][C]]).sort_values("delta"); b = T[T.test == "con B"][C].sort_values("delta")
fig, (l, r) = plt.subplots(1, 2, figsize=(4.8, 1.22), gridspec_kw=dict(wspace=.28))
for d, c, m, ls, off, lab in ((a, "#257de0", "o", "-", .13, "without the bids"), (b, "#1a1a19", "s", "--", -.13, "with the bids")):
    d = d[d.fold == "all"]; l.errorbar(-d.delta - off, d["abs"], yerr=[d["abs"] - d.abs_lo, d.abs_hi - d["abs"]], color=c, marker=m, ls=ls, lw=1.1, ms=3.4, elinewidth=.8, capsize=1.6, label=lab)
for k, c in zip("0123", ("#0f4a96", "#257de0", "#6aabf1", "#8c8c8c")):
    d = a[a.fold == k]; r.plot(-d.delta, 100 * d.g, color=c, marker="o", lw=1.1, ms=3.2); r.text(.4, 100 * d.g.iloc[0] + {"2": .35, "3": -.45}.get(k, 0), f"window {int(k)+1}", va="center", fontsize=8)
r.plot([-12.8, 0], [2, 2], color="#1a1a19", lw=.7, ls=(0, (2, 2)))
for ax, t in ((l, "MAE reduction over 112 days"), (r, r"\% reduction, without the bids")):
    ax.set_title(t, fontsize=9, pad=3); ax.set_xticks([-12, -4, -2, 0], ["12", "4", "2", "0"]); ax.set_xlabel(r"Seconds before the slot, $\Delta$", labelpad=1.5)
    ax.set_xlim(-12.8, .8 if ax is l else 3.9); ax.grid(axis="y", lw=.35, color="#dddddd"); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2, width=.5, pad=2)
l.set_ylim(0, .026); l.set_yticks([0, .01, .02], ["0", "0.01", "0.02"]); r.set_ylim(0, 10.6); r.set_yticks([0, 2, 4, 6, 8, 10], ["0", "2", "4", "6", "8", "10"])
l.legend(frameon=False, loc="upper left", fontsize=8, handlelength=2.2, borderaxespad=.1, labelspacing=.25)
fig.savefig(out, bbox_inches="tight", pad_inches=.01); print(out, h[["abs", "abs_lo", "abs_hi"]].round(4).values)
