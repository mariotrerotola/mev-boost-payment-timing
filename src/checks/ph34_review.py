"""PH34: checks raised by a review of draft 40. Exploratory; rules and predictions are in PREREGISTRATION.md (PH34).
python src/checks/ph34_review.py saved -> A (volatility with the bids), B (top 1%, no bids), C (time trend), D (December, no bids), from saved errors and forecasts
python src/checks/ph34_review.py fit   -> LightGBM at t_s with the bids: HT+B, HT+C+B and exchange data delayed by 1, 2, 4 s; saves the forecasts
python src/checks/ph34_review.py bids  -> B with the bids and E (delay), from the forecasts saved by fit
python src/checks/ph34_review.py december -> F: gain in the most volatile decile given the bids, median regression, December 1-20 (all relays) and the 111 test days
Output: results/noP/robust/ph34/"""
import os, sys, glob, time, numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [e.path for e in os.scandir(f"{ROOT}/src") if e.is_dir()]
Q = f"{ROOT}/results/noP/robust"; OUT = f"{Q}/ph34"; os.makedirs(OUT, exist_ok=True); GEN = 1606824023; rng = np.random.default_rng(34)
KEY = {4: ("HT+C+A", "us HT+C+A+B"), 2: ("HT+C+A", "us HT+C+A+B"), 0: ("HT+C", "us HT+C+B")}


def gain(d, a, b, reps=2000):
    """1 - MAE(a)/MAE(b), in percent, with a day-block bootstrap interval."""
    s = d.groupby("day")[[a, b]].sum().values; i = rng.integers(0, len(s), (reps, len(s))); z = 1 - s[i, 0].sum(1) / s[i, 1].sum(1)
    return 100 * (1 - s[:, 0].sum() / s[:, 1].sum()), 100 * np.quantile(z, .025), 100 * np.quantile(z, .975)


def f(v): return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"


def sigma60(slot, delta, path):
    """Realized volatility in the 60 s before the cutoff, as in vol_gain.py."""
    z = np.load(path); t0 = int(z["t0"]); r = np.nan_to_num(np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))); c = np.concatenate([[0], np.cumsum(r ** 2)])
    k = GEN + 12 * np.asarray(slot) - delta - t0; return np.sqrt(c[k] - c[k - 60])


def decile(x): return np.minimum((rankdata(x, method="ordinal") - 1) * 10 // len(x), 9).astype(int)


def topshare(d, a, b, q=.01, reps=1000):
    """Share of the value (ETH) held by the slots in the top q of forecasts a and b, per window; mean difference b - a with a day-block interval."""
    rows, Z = [], np.zeros(reps)
    for k, x in d.groupby("fold"):
        v = np.exp(x.y.values); _, g = np.unique(x.day.values, return_inverse=True); n = np.bincount(g); V = np.bincount(g, v); m = rng.multinomial(len(n), np.ones(len(n)) / len(n), reps); s = {}
        for c in (a, b, "y"):
            o = np.argsort(-x[c].values, kind="stable"); s[c] = 100 * v[o[:max(1, int(round(q * len(v))))]].sum() / v.sum(); o = o[:int(min(len(v), 12 * q * len(v)))]; go, vo = g[o], v[o]
            if c != "y":
                for r in range(reps):
                    w = m[r][go]; j = np.searchsorted(np.cumsum(w), q * (m[r] @ n)) + 1; assert j <= len(o); Z[r] += (1 if c == b else -1) * 100 * (vo[:j] @ w[:j]) / (m[r] @ V)
        rows.append((k, s[a], s[b], s["y"]))
    R = pd.DataFrame(rows, columns=["fold", "without_C", "with_C", "perfect"]); return R, (R.with_C - R.without_C).mean(), *np.quantile(Z / len(rows), [.025, .975])


def errors():
    F = pd.concat([pd.read_parquet(f"{Q}/ph33/fit_{k}.parquet") for k in range(4)]).pivot(index=["delta", "slot"], columns="conf", values="err").add_prefix("us ").reset_index()
    E = pd.read_parquet(f"{Q}/ph31/errors.parquet").merge(F, on=["delta", "slot"]); return E[E.groupby(["delta", "day"]).slot.transform("size") > 1000]


def saved():
    CEX = f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz"; E = errors(); rows = []
    print("A. guadagno della borsa per volatilita', senza e con le offerte (LightGBM, 112 giorni)")
    for t in (4, 2, 0):
        x = E[E.delta == t].copy(); x["s60"] = sigma60(x.slot, t, CEX); x["dec"] = x.groupby("fold").s60.transform(decile); a, b = KEY[t]
        for n, g in (("0-3", range(4)), ("4-6", range(4, 7)), ("7-8", (7, 8)), ("9", (9,))):
            y = x[x.dec.isin(list(g))]; u, v = gain(y, a, "HT"), gain(y, b, "us HT+B"); rb, rn = (y["us HT+B"] - y[b]).mean(), (y.HT - y[a]).mean()
            rows.append(dict(delta=t, deciles=n, no_bids=u[0], no_lo=u[1], no_hi=u[2], bids=v[0], lo=v[1], hi=v[2], mae_bids=y["us HT+B"].mean(), red_bids=rb, red_no_bids=rn))
            print(f"  {t} s decili {n}: senza {f(u)} | con {f(v)} | MAE con offerte {y['us HT+B'].mean():.3f}, riduzione {rb:.4f} (senza {rn:.4f})")
        y = x[x.dec == 9]; print("     decile 9 per finestra, con le offerte:", [f(gain(y[y.fold == k], b, "us HT+B")) for k in range(4)], "| quota della riduzione totale", round((y["us HT+B"] - y[b]).sum() / (x["us HT+B"] - x[b]).sum(), 3))
    pd.DataFrame(rows).to_csv(f"{OUT}/volatility_bids.csv", index=False)
    print("B. quota del valore nell'1% (e 5%) con la previsione piu' alta, senza offerte, tutti i giorni di test")
    P = pd.concat([pd.read_parquet(f"{ROOT}/results/noP/d0/preds/fold{k}_d0.parquet", columns=["slot", "y", "G_H+P+T", "G_H+C+P+T"]).assign(fold=k) for k in range(4)]); P["day"] = (GEN + 12 * P.slot) // 86400; P = P[P.y.notna()]
    for q in (.01, .05): R, m, lo, hi = topshare(P, "G_H+P+T", "G_H+C+P+T", q); print(f"  {q:.0%}:", R.round(1).values.tolist(), f"| differenza media {m:.2f} [{lo:.2f}, {hi:.2f}]"); R.to_csv(f"{OUT}/top{int(100 * q)}_nobids.csv", index=False)
    print("C. guadagno giornaliero, volatilita' e tempo")
    D = pd.read_csv(f"{Q}/vol_gain_days_d0.csv"); D = D[D.n > 1000].reset_index(drop=True); D["t"] = (pd.to_datetime(D.day) - pd.to_datetime(D.day).min()).dt.days
    for name, x in (("tutte le finestre", D), ("senza la finestra 1", D[D.fold > 0])):
        ls = np.log(x.sig.values); ls = (ls - ls.mean()) / ls.std(); t = x.t.values / 100; t = t - t.mean(); X = np.column_stack([np.ones(len(x)), ls, t, ls * t]); y = 100 * x.g.values
        XX = np.linalg.inv(X.T @ X); b = XX @ X.T @ y; u = (y - X @ b)[:, None] * X; S = u.T @ u
        for L in range(1, 8): c = u[L:].T @ u[:-L]; S += (1 - L / 8) * (c + c.T)
        se = np.sqrt(np.diag(XX @ S @ XX)); T, s = x.t.values, x.sig.values

        def part(i): r = np.corrcoef([rankdata(y[i]), rankdata(T[i]), rankdata(s[i])]); return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
        W = [np.where(T // 7 == j)[0] for j in np.unique(T // 7)]; bs = [part(np.concatenate([W[j] for j in rng.integers(0, len(W), len(W))])) for _ in range(2000)]
        print(f"  {name}, {len(x)} giorni: log sigma (1 dev. st.) {b[1]:.2f} (t {b[1] / se[1]:.1f}) | tempo (100 giorni) {b[2]:.2f} (t {b[2] / se[2]:.1f}) | interazione {b[3]:.2f} (t {b[3] / se[3]:.1f}) | rango parziale con il tempo {part(np.arange(len(x))):.2f} [{np.quantile(bs, .025):.2f}, {np.quantile(bs, .975):.2f}]")
    print("  medie per finestra: sigma", D.groupby("fold").sig.mean().round(4).tolist(), "guadagno", (100 * D.groupby("fold").g.mean()).round(1).tolist())
    print("D. quinta finestra (1-20 dicembre) senza offerte")
    P = pd.read_parquet(f"{Q}/ph19/preds_B_fold4.parquet", columns=["slot", "y", "HT", "C"]); P["day"] = (GEN + 12 * P.slot) // 86400; P = P[P.y.notna()]; P = P[P.groupby("day").y.transform("size") > 1000]; P["fold"] = 4
    assert GEN + 12 * P.slot.max() < pd.Timestamp("2026-12-21").timestamp()
    P["eC"] = (P.y - P.C).abs(); P["eHT"] = (P.y - P.HT).abs(); P["dec"] = decile(sigma60(P.slot, 0, f"{ROOT}/data/proc/cex_tb_2025-12-01_2026-12-20.npz"))
    print(f"  {P.day.nunique()} giorni, {len(P)} slot: MAE {P.eHT.mean():.4f} -> {P.eC.mean():.4f}, guadagno", f(gain(P, "eC", "eHT")), "| decile piu' volatile", f(gain(P[P.dec == 9], "eC", "eHT")), "| quattro piu' calmi", f(gain(P[P.dec < 4], "eC", "eHT")))
    R, m, lo, hi = topshare(P, "HT", "C"); print("  1% piu' alto:", R.round(1).values.tolist(), f"| differenza {m:.2f} [{lo:.2f}, {hi:.2f}]")


def fit():
    from joblib import Parallel, delayed
    from features import CexIndex, build_matrix
    import run_experiments as RE
    from relayscan_us import SEEN
    RE.NJOBS = 4; S = pd.read_parquet(f"{ROOT}/data/proc/slots_2025-12-01_2026-11-30.parquet"); z = np.load(f"{ROOT}/data/proc/cex_2025-12-01_2026-11-30.npz")
    cex = CexIndex(z["t0"], z["close"], z["vol"], z["trades"]); W = RE.folds(len(S)); day = pd.to_datetime(S.t_start, unit="s").dt.strftime("%Y-%m-%d").values
    B = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{ROOT}/data/proc/bids_live/*.parquet"))]); B = B[~B.index.duplicated()].reindex(S.slot.values)
    U = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{ROOT}/data/proc/bids_us/*.parquet"))]).groupby(level=0).max().reindex(S.slot.values)
    absr = pd.Series(np.abs(np.nan_to_num(np.diff(cex.lp, prepend=cex.lp[0]), nan=0.0))); X = {}
    for d in (0, 1, 2, 4):
        x = build_matrix(S, cex, d).drop(columns="fee_recipient")
        if d:                                                    # exchange data end d seconds before t_s; short window [t_s-12, t_s-d) as in PH31
            i, w = (S.t_start - d).values.astype(np.int64) - cex.t0, 12 - d
            x["a_logrv"] = np.log(cex.cs_r2[i] - cex.cs_r2[i - w] + 1e-12); x["a_absret"] = np.abs(cex.lp[i - 1] - cex.lp[i - 1 - w]); x["a_maxjump"] = absr.rolling(w, min_periods=1).max().values[i - 1]
            x["a_logvol"] = np.log1p(cex.cs_vol[i] - cex.cs_vol[i - w]); x["a_logtrades"] = np.log1p(cex.cs_tr[i] - cex.cs_tr[i - w])
            same = [c for c in x if c[:2] in ("h_", "t_")]; pd.testing.assert_frame_equal(x[same], X[0][same])      # history and calendar do not change
        v = np.fmax(B.ever_0.values, U.us_0.values); x["q_ever"] = np.log(np.where(v > 0, v, np.nan)); x["q_live"] = np.log(B.live_0.where(B.live_0 > 0)).values; X[d] = x
    ok = X[0].y.notna().values & (np.arange(len(S)) >= RE.SEQ_LEN + 1) & ~np.isin(day, list(SEEN))

    def one(k, d, name, g):
        t0 = time.time(); x = X[d]; c = [n for n in x if n[1:2] == "_" and n[0] in g]; tr, va, te = (i[ok[i]] for i in W[k]); m, info = RE.fit_lgb(x, c, tr, va); p = m.predict(x.loc[te, c])
        print(k, name, len(c), info, round(np.abs(p - x.y.values[te]).mean(), 4), round(time.time() - t0), "s", flush=True)
        return pd.DataFrame(dict(slot=S.slot.values[te], day=day[te], fold=k, conf=name, y=x.y.values[te], pred=p))
    J = [(k, 0, "HT+B", "htq") for k in range(4)] + [(k, 0, "HT+C+B", "htcq") for k in range(4)] + [(k, d, f"HT+C-{d}+B", "htcaq") for d in (1, 2, 4) for k in range(4)]
    R = pd.concat(Parallel(n_jobs=4, prefer="threads")(delayed(one)(*j) for j in J)); R.to_parquet(f"{OUT}/fit.parquet"); print("salvato", len(R), flush=True)


def bids():
    R = pd.read_parquet(f"{OUT}/fit.parquet"); R["err"] = (R.pred - R.y).abs(); E = errors(); E = E[E.delta == 0].set_index("slot"); R = R[R.slot.isin(E.index)]
    P = R.pivot(index=["slot", "day", "fold", "y"], columns="conf", values="err").reset_index(); s = E.loc[P.slot]
    print("controllo: scarto massimo dagli errori di PH33", np.abs(P["HT+B"].values - s["us HT+B"].values).max(), np.abs(P["HT+C+B"].values - s["us HT+C+B"].values).max(), "| slot", len(P), "giorni", P.day.nunique())
    print("E. borsa in ritardo, offerte e storia a t_s"); rows = []
    for d, c in ((0, "HT+C+B"), (1, "HT+C-1+B"), (2, "HT+C-2+B"), (4, "HT+C-4+B")):
        a = gain(P, c, "HT+B"); w = [gain(P[P.fold == k], c, "HT+B") for k in range(4)]; rows.append(dict(delay=d, gain=a[0], lo=a[1], hi=a[2], above_zero=sum(v[1] > 0 for v in w), ge2=sum(v[0] >= 2 for v in w))); print(f"  ritardo {d} s: {f(a)} | per finestra", [f(v) for v in w])
    pd.DataFrame(rows).to_csv(f"{OUT}/delay_bids.csv", index=False)
    print("B. quota del valore nell'1% (e 5%) con la previsione piu' alta, con le offerte (112 giorni)"); V = R.pivot(index=["slot", "day", "fold", "y"], columns="conf", values="pred").reset_index()
    for q in (.01, .05): T, m, lo, hi = topshare(V, "HT+B", "HT+C+B", q); print(f"  {q:.0%}:", T.round(1).values.tolist(), f"| differenza media {m:.2f} [{lo:.2f}, {hi:.2f}]"); T.to_csv(f"{OUT}/top{int(100 * q)}_bids.csv", index=False)


def december():
    from joblib import Parallel, delayed
    from relayscan_us import SEEN
    from lad_fast import lad
    CEX = f"{ROOT}/data/proc/cex_tb_2025-12-01_2026-12-20.npz"; dec = [f"2026-12-{k:02d}" for k in range(1, 21)]
    P = pd.concat([pd.read_parquet(p, columns=["slot", "y", "HT", "C"]) for p in sorted(glob.glob(f"{Q}/ph19/preds_[AB]_fold*.parquet"))]).set_index("slot")
    B = pd.concat([pd.read_parquet(p, columns=["best_0"]).assign(day=os.path.basename(p)[:10]) for p in sorted(glob.glob(f"{Q}/bids_days/*.parquet"))]); D = P.join(B, how="inner"); D = D[D.day <= dec[-1]]
    U = pd.concat([pd.read_parquet(p, columns=["us_0"]) for p in (f"{ROOT}/data/proc/bids_us/{d}.parquet" for d in sorted(set(D.day))) if os.path.exists(p)]).groupby(level=0).max().us_0.reindex(D.index)
    D["old"] = D.best_0.where(D.best_0 > 0); D["new"] = np.fmax(D.old.values, U.values); rows = []

    def day(b, d, excl):
        E = D[D[b].notna()]; E = E[E.groupby("day").y.transform("size") > 1000].assign(lb=lambda x: np.log(x[b])); T = E[(E.day < d) & ~(excl & E.day.isin(SEEN))].sample(20000, random_state=0); t = E[E.day == d]; out = {}
        for c in ("HT", "C"): w = lad(T[["lb", c]].values, T.y); out[c] = np.abs(w[0] + t[["lb", c]].values @ w[1:] - t.y.values)
        return pd.DataFrame(out, index=t.index).assign(day=d)
    for b, excl in (("old", False), ("old", True), ("new", True)):
        E = pd.concat(Parallel(n_jobs=6)(delayed(day)(b, d, excl) for d in dec)); s = sigma60(E.index.values, 0, CEX); assert GEN + 12 * E.index.max() < pd.Timestamp("2026-12-21").timestamp()
        for name, x in (("tutti", E), ("decile piu' volatile", E[s >= np.quantile(s, .9)]), ("quattro piu' calmi", E[s < np.quantile(s, .4)])):
            g = gain(x, "C", "HT"); up = int((x.groupby("day")[["HT", "C"]].sum().pipe(lambda v: v.C < v.HT)).sum()); rows.append(dict(offerte=b, senza8=excl, slot=name, n=len(x), giorni=x.day.nunique(), guadagno=g[0], lo=g[1], hi=g[2], mae_HT=x.HT.mean(), mae_C=x.C.mean(), giorni_su=up))
    C = pd.read_parquet(f"{Q}/ph33/calib_ever.parquet"); C = C[C["e_bid+HT"].notna()].copy(); C["s"] = sigma60(C.index.values, 0, CEX); C["dec"] = C.groupby("fold").s.transform(decile)
    for name, x in (("tutti", C), ("decile piu' volatile", C[C.dec == 9]), ("quattro piu' calmi", C[C.dec < 4])):
        g = gain(x, "e_bid+HCT", "e_bid+HT"); rows.append(dict(offerte="111 giorni", senza8=True, slot=name, n=len(x), giorni=x.day.nunique(), guadagno=g[0], lo=g[1], hi=g[2], mae_HT=x["e_bid+HT"].mean(), mae_C=x["e_bid+HCT"].mean(), giorni_su=[round(gain(x[x.fold == k], "e_bid+HCT", "e_bid+HT", 50)[0], 1) for k in range(4)]))
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/december_volatile.csv", index=False); print(T.round(4).to_string())


{"saved": saved, "fit": fit, "bids": bids, "december": december}[sys.argv[1]]()
