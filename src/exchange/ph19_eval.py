"""PH19 second stage and rules. python src/exchange/ph19_eval.py A|B -> results/noP/robust/ph19/report_{A,B}.md, gains_{A,B}.csv
Second stage: LAD of y on [log bid at t_s, first-stage forecast], fitted on earlier test days only (expanding, daily)."""
import os, sys, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph19"
PHASE = sys.argv[1]
def load(ph):
    P = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{OUT}/preds_{ph}_fold*.parquet"))]).set_index("slot")
    P["fold"] = 0
    for f in sorted(glob.glob(f"{OUT}/preds_{ph}_fold*.parquet")): P.loc[pd.read_parquet(f, columns=["slot"]).slot, "fold"] = int(f[-9])
    P["phase"] = ph; return P
P = load("A") if PHASE == "A" else pd.concat([load("A"), load("B")])
B = pd.concat([pd.read_parquet(f, columns=["best_0"]).assign(day=os.path.basename(f)[:10]) for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))])
D = P.join(B, how="inner"); D = D[D.best_0.notna() & (D.best_0 > 0)]
D = D[D.groupby("day").y.transform("size") > 1000].copy(); D["lb"] = np.log(D.best_0)
z = np.load(sorted(glob.glob(f"{ROOT}/data/proc/cex_tb_*.npz"))[-1]); t0 = int(z["t0"]); lr = np.diff(np.log(z["close"]), prepend=np.log(z["close"][0]))
c2 = np.concatenate([[0], np.cumsum(lr ** 2)]); GEN = 1606824023; cut = (GEN + 12 * D.index.values) - t0
D["s60"] = np.sqrt(c2[cut] - c2[cut - 60])
CONF = [c for c in P.columns if c not in ("y", "fold", "phase")]
days = sorted(D.day.unique()); evald = [d for d in days[1:] if (D.loc[D.day == d, "phase"] == PHASE).all()]
def fit_day(d):
    trn = D[D.day < d].sample(min((D.day < d).sum(), 20000), random_state=0); tst = D[D.day == d]; out = {}
    for c in CONF:
        q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[["lb", c]], trn.y)
        out[c] = np.abs(q.predict(tst[["lb", c]]) - tst.y.values)
    return pd.DataFrame(out, index=tst.index)
E = pd.concat(Parallel(n_jobs=12)(delayed(fit_day)(d) for d in evald)); E = E.join(D[["day", "fold", "s60"]])
top = E.s60 >= E.s60.quantile(0.9)
def daysum(F): return F.groupby("day")[CONF].sum(), F.groupby("day").size()
rng = np.random.default_rng(0)
def boot(F, stat, reps=1000):
    S, N = daysum(F); dd = S.index.values; est = stat(S.sum() / N.sum()); bs = []
    for _ in range(reps):
        i = rng.integers(0, len(dd), len(dd)); bs.append(stat(S.iloc[i].sum() / N.iloc[i].sum()))
    bs = np.array(bs); return est, np.quantile(bs, 0.025), np.quantile(bs, 0.975), bs
g = lambda m, c: 1 - m[c] / m["HT"]
rows, L = [], [f"# PH19 fase {PHASE}\n", f"giorni valutati {E.day.nunique()}, slot {len(E)}\n"]
for c in CONF:
    est, lo, hi, _ = boot(E, lambda m, c=c: g(m, c)); rows.append(dict(conf=c, gain=est, lo=lo, hi=hi))
    for k, F in E.groupby("fold"): rows[-1][f"gain_f{k}"] = g(F[CONF].mean(), c)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/gains_{PHASE}.csv", index=False); L.append(T.round(4).to_string(index=False) + "\n")
gC = T.set_index("conf").loc["C"]
if gC.gain >= 0.01 and gC.lo > 0:
    est, lo, hi, _ = boot(E, lambda m: g(m, "V") / g(m, "C"))
    L.append(f"H1 rapporto g(V)/g(C) = {est:.3f} [{lo:.3f}, {hi:.3f}] -> {'passa' if est < 0.30 and hi < 0.50 else 'non passa'}")
else: L.append(f"H1 non valutabile: g(C) = {gC.gain:.4f} [{gC.lo:.4f}, {gC.hi:.4f}]")
ps, res = [], []
for x in "AJQRO":
    est, lo, hi, bs = boot(E, lambda m, x=x: g(m, f"V+{x}") - g(m, "V")); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    res.append([x, est, lo, hi, p])
order = np.argsort([r[4] for r in res]); padj = {}; run = 0.0
for j, i in enumerate(order): run = max(run, min(1.0, (5 - j) * res[i][4])); padj[res[i][0]] = run
for x, est, lo, hi, p in res:
    ok = est >= 0.005 and lo > 0 and padj[x] < 0.05
    L.append(f"H2 {x}: g(V+{x}) - g(V) = {est:.4f} [{lo:.4f}, {hi:.4f}], p = {p:.3f}, p Holm = {padj[x]:.3f} -> {'passa' if ok else 'non passa'}")
est, lo, hi, _ = boot(E[top], lambda m: g(m, "C"))
L.append(f"H4 g(C) nel decile più volatile = {est:.4f} [{lo:.4f}, {hi:.4f}] -> {'passa' if est >= 0.02 and lo > 0 else 'non passa'}")
for x in ["V", "A", "J", "Q", "R", "O"]:
    est, lo, hi, _ = boot(E, lambda m, x=x: g(m, "ALL") - g(m, f"ALL-{x}")); L.append(f"esclusione {x} (descrittiva): perdita {est:.4f} [{lo:.4f}, {hi:.4f}]")
open(f"{OUT}/report_{PHASE}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
