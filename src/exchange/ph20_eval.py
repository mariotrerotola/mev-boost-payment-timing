"""PH20 (and PH22) second stage and rules. python src/exchange/ph20_eval.py A|B [END]
-> results/noP/robust/ph20/report_{A,B}.md, gains_{A,B}.csv
Second stage as PH19: LAD of y on [log bid at t_s, first-stage forecast], fitted on earlier days with PH20 forecasts
(expanding, daily, first day excluded). Bootstrap: blocks of one day, 1000 replicates, all days of the phase pooled.
Phase A reads no December file: bids glob and CEX file are restricted explicitly."""
import os, sys, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph20"
PHASE = sys.argv[1]; END = "2026-11-30" if PHASE == "A" else sys.argv[2]; TEST0 = "2026-12-21"; GEN = 1606824023


def load(ph):
    fs = sorted(glob.glob(f"{OUT}/preds_{ph}_d0_fold*.parquet"))
    return pd.concat([pd.read_parquet(f).assign(fold=int(f[-9]), phase=ph) for f in fs]).set_index("slot")


P = load("A") if PHASE == "A" else pd.concat([load("A"), load("B")])
bid_files = [f for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))
             if os.path.basename(f)[:10] <= "2026-11-30" or (PHASE == "B" and TEST0 <= os.path.basename(f)[:10] <= END)]
B = pd.concat([pd.read_parquet(f, columns=["best_0"]).assign(day=os.path.basename(f)[:10]) for f in bid_files])
D = P.join(B, how="inner"); D = D[D.best_0.notna() & (D.best_0 > 0)]
D = D[D.groupby("day").y.transform("size") > 1000].copy(); D["lb"] = np.log(D.best_0)
z = np.load(f"{ROOT}/data/proc/cex_tb_2025-12-01_{END}.npz"); t0 = int(z["t0"])
lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0])); c2 = np.concatenate([[0], np.cumsum(lr ** 2)])
cut = (GEN + 12 * D.index.values) - t0; D["s60"] = np.sqrt(c2[cut] - c2[cut - 60])
CONF = [c for c in P.columns if c not in ("y", "fold", "phase", "d_gap")]
days = sorted(D.day.unique()); evald = [d for d in days[1:] if (D.loc[D.day == d, "phase"] == PHASE).all()]


def fit_day(d):
    trn = D[D.day < d].sample(min((D.day < d).sum(), 20000), random_state=0); tst = D[D.day == d]; out = {}
    for c in CONF:
        q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[["lb", c]], trn.y)
        out[c] = np.abs(q.predict(tst[["lb", c]]) - tst.y.values)
    return pd.DataFrame(out, index=tst.index)


E = pd.concat(Parallel(n_jobs=8)(delayed(fit_day)(d) for d in evald)); E = E.join(D[["day", "fold", "s60"]])
E.to_parquet(f"{OUT}/errors_{PHASE}.parquet")
rng = np.random.default_rng(0)


def boot(F, stat, reps=1000, a=0.05):
    S = F.groupby("day")[CONF].sum(); N = F.groupby("day").size(); est = stat(S.sum() / N.sum()); bs = []
    for _ in range(reps):
        i = rng.integers(0, len(S), len(S)); bs.append(stat(S.iloc[i].sum() / N.iloc[i].sum()))
    bs = np.array(bs); return est, np.quantile(bs, a / 2), np.quantile(bs, 1 - a / 2)


g = lambda m, c: 1 - m[c] / m["HT"]
L = [f"# PH20 fase {PHASE}{' (esplorativa)' if PHASE == 'A' else ' (confermativa)'}\n",
     f"giorni valutati {E.day.nunique()}, slot {len(E)}; MAE(offerta + H+T) = {E.HT.mean():.4f}\n"]
rows = []
for c in CONF:
    est, lo, hi = boot(E, lambda m, c=c: g(m, c)); rows.append(dict(conf=c, mae=E[c].mean(), gain=est, lo=lo, hi=hi))
    for k, F in E.groupby("fold"): rows[-1][f"gain_f{k}"] = g(F[CONF].mean(), c)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/gains_{PHASE}.csv", index=False); L.append(T.round(4).to_string(index=False) + "\n")
pp = lambda x: f"{100 * x:.2f}"
est, lo, hi = boot(E, lambda m: g(m, "V+D") - g(m, "V+A"))
L.append(f"(a) g(V+D) - g(V+A) = {pp(est)} [{pp(lo)}, {pp(hi)}] punti -> {'passa' if est >= 0.005 and lo > 0 else 'non passa'}")
gest, glo, ghi = boot(E, lambda m: g(m, "V+A") - g(m, "V"))
num, nlo, nhi = boot(E, lambda m: g(m, "V+A+D") - g(m, "V+D"))
if gest >= 0.005 and glo > 0:
    est, lo, hi = boot(E, lambda m: 1 - (g(m, "V+A+D") - g(m, "V+D")) / (g(m, "V+A") - g(m, "V")))
    L.append(f"(b) q = {est:.3f} [{lo:.3f}, {hi:.3f}] (numeratore g(V+A+D)-g(V+D) = {pp(num)} [{pp(nlo)}, {pp(nhi)}], "
             f"denominatore g(V+A)-g(V) = {pp(gest)} [{pp(glo)}, {pp(ghi)}] punti) -> {'passa' if est >= 0.70 and lo >= 0.50 else 'non passa'}")
else:
    L.append(f"(b) non valutabile: g(V+A)-g(V) = {pp(gest)} [{pp(glo)}, {pp(ghi)}] punti")
est, lo, hi = boot(E, lambda m: g(m, "V+A+D") - g(m, "V+A"))
L.append(f"(c) g(V+A+D) - g(V+A) = {pp(est)} [{pp(lo)}, {pp(hi)}] punti -> {'passa' if est >= 0.005 and lo > 0 else 'non passa'}")
est, lo, hi = boot(E, lambda m: g(m, "ALL") - g(m, "ALL-R"), a=0.10)
L.append(f"PH22 δ = g(ALL) - g(ALL-R) = {pp(est)} [IC 90% {pp(lo)}, {pp(hi)}] punti -> "
         f"{'equivalente' if lo > -0.005 and hi < 0.005 else 'non equivalente'}{' (solo descrittivo in fase A)' if PHASE == 'A' else ''}")
L.append("\nDescrittivi")
for a_, b_ in [("ALL+D", "ALL"), ("D", "A"), ("a12", "rv12"), ("a12+rv12", "rv12"), ("a12+rv12", "a12")]:
    est, lo, hi = boot(E, lambda m, a_=a_, b_=b_: g(m, a_) - g(m, b_))
    L.append(f"g({a_}) - g({b_}) = {pp(est)} [{pp(lo)}, {pp(hi)}] punti")
top = E.s60 >= E.s60.quantile(0.9)
for c in ["V+A", "V+D", "V+A+D"]:
    est, lo, hi = boot(E[top], lambda m, c=c: g(m, c)); L.append(f"decile più volatile: g({c}) = {pp(est)} [{pp(lo)}, {pp(hi)}]")
open(f"{OUT}/report_{PHASE}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
