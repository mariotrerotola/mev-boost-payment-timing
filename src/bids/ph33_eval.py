"""PH33 C and D: bid results with the Ultra Sound bids, same formulas as PH25, PH30, PH31, PH32.
python src/bids/ph33_eval.py -> results/noP/robust/ph33/{report.md,folds.csv,bid.csv,absdiff.csv}"""
import os, sys, glob, numpy as np, pandas as pd
sys.path[:0] = [e.path for e in os.scandir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) if e.is_dir()]; from relayscan_us import ROOT
R = f"{ROOT}/results/noP/robust"; O = f"{R}/ph33"; L = ["# PH33: offerte con Ultra Sound\n"]
q95 = lambda z: np.percentile(z, [2.5, 97.5])


def boot(G, cols):
    g = G.groupby("day")[cols].sum(); n = G.groupby("day").size().values; i = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
    return g.values, g.values[i].sum(1), n.sum(), n[i].sum(1)


def gain(G, a, b):                                           # as in ph31_eval.py
    v, s, n, m = boot(G, [a, b]); d = (s[:, 1] - s[:, 0]) / m; t = v.sum(0); r = 1 - s[:, 0] / s[:, 1]
    return dict(g=1 - t[0] / t[1], lo=q95(r)[0], hi=q95(r)[1], mae_base=t[1] / n, mae=t[0] / n, abs=(t[1] - t[0]) / n, abs_lo=q95(d)[0], abs_hi=q95(d)[1])


def models(D, us):
    """D: errors of PH31 with the retrained columns; us = '|us' for the new bids, '' for the old ones."""
    rows = []
    for d in (4, 2, 0):
        A = "+A" if d else ""
        for lab, a, b in (("senza B", f"HT+C{A}", "HT"), ("con B", f"HT+C{A}+B{us}", f"HT+B{us}"), ("B dato HT", f"HT+B{us}", "HT"), ("B dato HT+C", f"HT+C{A}+B{us}", f"HT+C{A}")):
            for k in ("all", 0, 1, 2, 3):
                G = D[D.delta == d]; G = G if k == "all" else G[G.fold == k]; rows.append(dict(delta=d, test=lab, fold=k) | gain(G, a, b))
    return pd.DataFrame(rows)


def absdiff(D, us):                                          # as in ph32_absdiff.py
    rows = []
    for d in (4, 2, 0):
        A = "+A" if d else ""
        for k in ("all", 0, 1, 2, 3):
            G = D[D.delta == d]; G = G if k == "all" else G[G.fold == k]
            X = pd.DataFrame(dict(day=G.day, a=G["HT"] - G[f"HT+C{A}"], b=G[f"HT+B{us}"] - G[f"HT+C{A}+B{us}"], n=1)).groupby("day").sum().values
            i = np.random.default_rng(0).integers(0, len(X), (2000, len(X))); s = X[i].sum(1); t = X.sum(0); lo, hi = q95((s[:, 0] - s[:, 1]) / s[:, 2]); sl, sh = q95(s[:, 1] / s[:, 0])
            rows.append(dict(delta=d, fold=k, senza=t[0] / t[2], con=t[1] / t[2], diff=(t[0] - t[1]) / t[2], lo=lo, hi=hi, quota=t[1] / t[0], quota_lo=sl, quota_hi=sh))
    return pd.DataFrame(rows)


def count(T, d, lab): G = T[(T.delta == d) & (T.test == lab) & (T.fold != "all")]; return int(((G.g >= .02) & (G.lo > 0)).sum())
def tot(T, d, lab): return T[(T.delta == d) & (T.test == lab) & (T.fold == "all")].iloc[0]
def wins(T, d, lab): return " ".join(f"{100*x:.2f}" for x in T[(T.delta == d) & (T.test == lab) & (T.fold != "all")].g)


def rules46(T, lab):
    out = [f"{lab}"]; ok4 = all(count(T, d, "B dato HT") >= 3 for d in (4, 2)); ok5 = all(abs(tot(T, d, "senza B").g - tot(T, d, "con B").g) <= .005 for d in (4, 2)); k6 = {d: count(T, d, "con B") for d in (4, 2, 0)}
    for d in (4, 2, 0):
        for t in ("senza B", "con B", "B dato HT", "B dato HT+C"): r = tot(T, d, t); out.append(f"  {d} s, {t}: {100*r.g:.2f}% [{100*r.lo:.2f}, {100*r.hi:.2f}] MAE {r.mae_base:.4f} -> {r.mae:.4f} (diff {r['abs']:.4f} [{r.abs_lo:.4f}, {r.abs_hi:.4f}]); finestre {wins(T, d, t)}; k={count(T, d, t)}/4")
    out.append(f"  (4) offerte data la storia: {'REGGE' if ok4 else 'CADE'}; (5) circa altrettanto: {'REGGE' if ok5 else 'CADE'}; (6) borsa date le offerte, finestre >= 2%: {k6} -> {'la conclusione CAMBIA' if max(k6.values()) >= 3 else 'non passa a nessun istante'}")
    return "\n".join(out)


# ---- models
E = pd.read_parquet(f"{R}/ph31/errors.parquet"); N = pd.concat([pd.read_parquet(f"{O}/fit_{k}.parquet") for k in range(4)]); W = N.pivot(index=["delta", "slot"], columns="conf", values="err").add_suffix("|us").reset_index()
D = E.merge(W, on=["delta", "slot"], how="left", validate="1:1"); D = D[D.groupby(["delta", "day"]).slot.transform("size") > 1000]
assert D["HT+B|us"].notna().all() and D.day.nunique() == 112 and (D.groupby("delta").size() == len(D) // 3).all(); L.append(f"modelli: {D.day.nunique()} giorni, {len(D)//3} slot")
Tn, To = models(D, "|us"), models(D, ""); Tn.to_csv(f"{O}/folds.csv", index=False); L += [rules46(Tn, "CON Ultra Sound"), rules46(To, "SENZA (PH31, stesso codice)")]
X = absdiff(D, "|us"); X.to_csv(f"{O}/absdiff.csv", index=False); L += ["differenza fra i guadagni in MAE, con Ultra Sound", X.round(4).to_string(), "senza", absdiff(D, "").query("fold == 'all'").round(4).to_string()]
f = f"{O}/fit_1_noval.parquet"
if os.path.exists(f):
    V = pd.read_parquet(f).pivot(index=["delta", "slot"], columns="conf", values="err").add_suffix("|us"); D2 = D.set_index(["delta", "slot"]); a = D2.loc[V.index.intersection(D2.index), V.columns]; D2.loc[a.index, V.columns] = V.loc[a.index].values
    Tv = models(D2.reset_index(), "|us"); L.append(rules46(Tv, "finestra 2 senza i tre giorni mancanti in validazione"))
else: Tv = None


# ---- calibrated bid
def bid(mode):
    C = pd.read_parquet(f"{O}/calib_{mode}.parquet"); d0 = C.day.min(); return C[C.day > d0]


def bidtable(C):
    M = D[D.delta != 0].pivot(index="slot", columns="delta", values="HT+C"); MA = D[D.delta != 0].pivot(index="slot", columns="delta", values="HT+C+A"); C = C.copy()
    for d in (4, 2): C[f"lgb{d}"] = M[d].reindex(C.index).values; C[f"lgbA{d}"] = MA[d].reindex(C.index).values
    rows = []
    for k, G in [*C.groupby("fold"), ("all", C)]:
        r = dict(fold=k, n=len(G), days=G.day.nunique(), cover=G.b_0.notna().mean(), bid4=G["e_bid-4"].mean(), bid2=G["e_bid-2"].mean(), bid0=G.e_bid0.mean(), GRU12=G.e_GRU12.mean(), GRU0=G.e_GRU0.mean(), lgb4=G.lgb4.mean(), lgb2=G.lgb2.mean(), lgbA4=G.lgbA4.mean(), lgbA2=G.lgbA2.mean())
        for lab, a, b in (("gru", "e_bid+gru", "e_bid0"), ("cex", "e_bid+HCT", "e_bid+HT")): z = gain(G.dropna(subset=[a, b]), a, b); r[lab], r[lab + "_lo"], r[lab + "_hi"] = z["g"], z["lo"], z["hi"]
        rows.append(r)
    return pd.DataFrame(rows)


def rules13(B, lab):
    F = B[B.fold != "all"]; a = B[B.fold == "all"].iloc[0]
    w = {t: [int((F[f"bid{t}"] > F[c]).sum()) for c in (f"lgb{t}", f"lgbA{t}", "GRU12")] for t in (4, 2)}; r = a.bid0 / a.GRU0; k = int(((F.gru >= .02) & (F.gru_lo > 0)).sum())
    return (f"{lab}: MAE offerta {a.bid4:.4f} / {a.bid2:.4f} / {a.bid0:.4f} a -4/-2/0 s (GRU {a.GRU12:.4f} a 12 s, {a.GRU0:.4f} a 0 s; LightGBM {a.lgb4:.4f}, {a.lgb2:.4f}; con A {a.lgbA4:.4f}, {a.lgbA2:.4f}); copertura a 0 s {a.cover:.4f}, slot {int(a.n)}, giorni {int(a.days)}\n"
            f"  (1) finestre in cui l'offerta e' peggiore [LightGBM, LightGBM con A, GRU a 12 s]: -4 s {w[4]}, -2 s {w[2]} -> {'REGGE' if min(w[4] + w[2]) == 4 else 'CADE'}\n"
            f"  (2) rapporto offerta/GRU a 0 s {r:.3f} -> {'REGGE' if .45 <= r <= .55 else 'CADE'}\n"
            f"  (3) offerta + GRU: {100*a.gru:.2f}% [{100*a.gru_lo:.2f}, {100*a.gru_hi:.2f}], finestre {' '.join(f'{100*x:.2f}' for x in F.gru)}, k={k}/4 -> {'REGGE' if k >= 3 else 'CADE'}\n"
            f"  calibrata, borsa data l'offerta (PH30 c): {100*a.cex:.2f}% [{100*a.cex_lo:.2f}, {100*a.cex_hi:.2f}], finestre {' '.join(f'{100*x:.2f}' for x in F.cex)}, k={int(((F.cex >= .02) & (F.cex_lo > 0)).sum())}/4")


C = bid("ever"); B0 = bidtable(C); B0.to_csv(f"{O}/bid.csv", index=False); L += ["", rules13(B0, "CON Ultra Sound"), B0.round(4).T.to_string()]
P30 = pd.read_csv(f"{R}/ph30/folds.csv"); P30 = P30[P30.bid == "ever"].reset_index(drop=True); L.append("SENZA (PH30): " + " / ".join(f"{x:.4f}" for x in P30[P30.fold == "all"][["bid-4", "bid-2", "bid0"]].values[0]))
for t in (-4, -2, 0):
    o, v, u = C[f"old_{t}"], C[f"b_{t}"], C[f"us_{t}"]; ch = (v > o * (1 + 1e-12)) | (o.isna() & v.notna()); L.append(f"offerta piu' alta cambiata a {t} s: {ch.mean():.4f} degli slot; aumento mediano dove cambia {(v / o - 1)[ch & o.notna()].median():.4f}; copertura {o.notna().mean():.4f} -> {v.notna().mean():.4f}; slot con offerte Ultra Sound {u.notna().mean():.4f}")
if os.path.exists(f"{O}/calib_old.parquet"):
    Z = bidtable(bid("old")); m = max(np.abs(Z[a].values - P30[b].values).max() for a, b in (("bid4", "bid-4"), ("bid2", "bid-2"), ("bid0", "bid0"), ("gru", "b"), ("cex", "c"))); L.append(f"controllo del codice (offerte vecchie contro PH30): scarto massimo {m:.2e}")
for m, lab in (("lodo", "calibrata su tutti gli altri giorni"), ("live", "ultima offerta di ogni costruttore negli altri relay")):
    if not os.path.exists(f"{O}/calib_{m}.parquet"): continue
    Z = bidtable(bid(m)); c = ["bid4", "bid2", "bid0"]; L += ["", rules13(Z, lab), f"  spostamento massimo del MAE rispetto alla principale: {np.abs(Z[c] - B0[c]).max().max():.4f}"]

# ---- D: gaps of the archive
days = sorted(D.day.unique()); U = pd.concat([pd.read_parquet(f"{ROOT}/data/proc/bids_us/{d}.parquet", columns=["n"]) for d in days]).groupby(level=0).max(); hole = []
for d in days:
    a = (int(pd.Timestamp(d, tz="UTC").timestamp()) - 1606824023 + 11) // 12; s = np.arange(a, a + 7200); no = ~np.isin(s, U.index.values[U.n.values > 0]); e = np.flatnonzero(np.diff(np.r_[0, no.view(np.int8), 0])); hole += [s[i:j] for i, j in zip(e[::2], e[1::2]) if j - i >= 30]
H = np.concatenate(hole) if hole else np.array([], int); sh = len(H) / (7200 * len(days)); inh = D[D.delta == 0].slot.isin(H).mean()
L += ["", f"D. buchi di almeno 30 slot senza Ultra Sound: {len(hole)} sequenze, {len(H)} slot = {100*sh:.2f}% dei {7200*len(days)} slot di test ({100*inh:.2f}% di quelli con pagamento); piu' lunga {max(map(len, hole), default=0)} slot"]
if sh > .01: L += [rules46(models(D[~D.slot.isin(H)], "|us"), "senza gli slot nei buchi"), rules13(bidtable(C[~C.index.isin(H)]), "senza gli slot nei buchi")]
open(f"{O}/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
