"""PH21 second stage and rule (PREREGISTRATION.md, PH21). python src/exchange/ph21_eval.py A|B [END]
-> results/noP/robust/ph20/report21_{A,B}.md
First stage: preds_{phase}_d4_fold*.parquet from src/exchange/ph20_stage1.py with delta 4 (CEX cutoff t_s-4).
For tau in (-4, -2, 0, +2 descriptive): LAD of y on [log best_tau, forecast] and on [log best_tau] alone, fitted on earlier
days (expanding, daily), on rows with a bid at -4, -2 and 0. Bootstrap: blocks of one day, 1000 replicates."""
import os, sys, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import QuantileRegressor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{ROOT}/results/noP/robust"; OUT = f"{R}/ph20"
PHASE = sys.argv[1]; END = "2026-11-30" if PHASE == "A" else sys.argv[2]; TEST0 = "2026-12-21"
TAUS = [-4, -2, 0, 2]


def load(ph):
    fs = sorted(glob.glob(f"{OUT}/preds_{ph}_d4_fold*.parquet"))
    return pd.concat([pd.read_parquet(f).assign(fold=int(f[-9]), phase=ph) for f in fs]).set_index("slot")


P = load("A") if PHASE == "A" else pd.concat([load("A"), load("B")])
FC = [c for c in P.columns if c not in ("y", "fold", "phase", "d_gap")]
bid_files = [f for f in sorted(glob.glob(f"{R}/bids_days/*.parquet"))
             if os.path.basename(f)[:10] <= "2026-11-30" or (PHASE == "B" and TEST0 <= os.path.basename(f)[:10] <= END)]
B = pd.concat([pd.read_parquet(f, columns=[f"best_{t}" for t in TAUS]).assign(day=os.path.basename(f)[:10]) for f in bid_files])
D = P.join(B, how="inner")
D = D[np.all([D[f"best_{t}"].notna() & (D[f"best_{t}"] > 0) for t in (-4, -2, 0)], axis=0)]
D = D[D.groupby("day").y.transform("size") > 1000].copy()
for t in TAUS: D[f"lb{t}"] = np.log(D[f"best_{t}"].where(D[f"best_{t}"] > 0))
days = sorted(D.day.unique()); evald = [d for d in days[1:] if (D.loc[D.day == d, "phase"] == PHASE).all()]


def fit_day(d):
    out = {}
    for t in TAUS:
        lb = f"lb{t}"; Dt = D[D[lb].notna()]
        trn = Dt[Dt.day < d].sample(min((Dt.day < d).sum(), 20000), random_state=0); tst = Dt[Dt.day == d]
        q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[[lb]], trn.y)
        out[f"{t}|bid"] = pd.Series(np.abs(q.predict(tst[[lb]]) - tst.y.values), index=tst.index)
        for c in FC:
            q = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(trn[[lb, c]], trn.y)
            out[f"{t}|{c}"] = pd.Series(np.abs(q.predict(tst[[lb, c]]) - tst.y.values), index=tst.index)
    return pd.DataFrame(out)


E = pd.concat(Parallel(n_jobs=8)(delayed(fit_day)(d) for d in evald)); E = E.join(D[["day", "fold"]])
E.to_parquet(f"{OUT}/errors21_{PHASE}.parquet")
COLS = [c for c in E.columns if "|" in c]; rng = np.random.default_rng(0)
core = E[[f"{t}|bid" for t in (-4, -2, 0)]].notna().all(axis=1); E0 = E[core]


def boot(F, stat, cols, reps=1000, a=0.05):
    S = F.groupby("day")[cols].sum(); N = F.groupby("day")[cols].count(); est = stat(S.sum() / N.sum()); bs = []
    for _ in range(reps):
        i = rng.integers(0, len(S), len(S)); bs.append(stat(S.iloc[i].sum() / N.iloc[i].sum()))
    bs = np.array(bs); return est, np.quantile(bs, a / 2), np.quantile(bs, 1 - a / 2)


IA = lambda m, t, x="A": m[f"{t}|V"] - m[f"{t}|V+{x}"]
IH = lambda m, t: m[f"{t}|bid"] - m[f"{t}|HT"]
L = [f"# PH21 fase {PHASE}{' (esplorativa)' if PHASE == 'A' else ' (confermativa)'}\n",
     f"giorni valutati {E0.day.nunique()}, slot con offerta a -4, -2 e 0 s: {len(E0)}\n", "MAE per τ (sola offerta; offerta + previsione):"]
for t in TAUS:
    F = E0 if t != 2 else E0[E0["2|bid"].notna()]
    L.append(f"τ={t:+d}: " + ", ".join(f"{c.split('|')[1]} {F[c].mean():.4f}" for c in COLS if c.startswith(f"{t}|"))
             + ("  (descrittivo, righe con offerta a +2 s)" if t == 2 else ""))
for t in (-4, -2, 0):
    est, lo, hi = boot(E0, lambda m, t=t: IA(m, t), COLS); L.append(f"I_A({t:+d}) = {est:.5f} [{lo:.5f}, {hi:.5f}]")
    est, lo, hi = boot(E0, lambda m, t=t: IH(m, t), COLS); L.append(f"I_H({t:+d}) = {est:.5f} [{lo:.5f}, {hi:.5f}]")
rA = lambda m, x="A": IA(m, 0, x) / IA(m, -4, x); rH = lambda m: IH(m, 0) / IH(m, -4)
_, loA, _ = boot(E0, lambda m: IA(m, -4), COLS); _, loH, _ = boot(E0, lambda m: IH(m, -4), COLS)
if not (loA > 0 and loH > 0):
    L.append(f"PH21 non valutabile: limite inferiore di I_A(-4) {loA:.5f}, di I_H(-4) {loH:.5f}")
    open(f"{OUT}/report21_{PHASE}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); sys.exit()
est1, lo1, hi1 = boot(E0, rA, COLS); c1 = est1 <= 0.5 and hi1 < 1
est2, lo2, hi2 = boot(E0, lambda m: rA(m) - rH(m), COLS); c2 = hi2 < 0
L.append(f"(1) I_A(0)/I_A(-4) = {est1:.3f} [{lo1:.3f}, {hi1:.3f}] -> {'passa' if c1 else 'non passa'}")
L.append(f"(2) I_A(0)/I_A(-4) - I_H(0)/I_H(-4) = {est2:.3f} [{lo2:.3f}, {hi2:.3f}] -> {'passa' if c2 else 'non passa'}")
L.append("esito: " + ("incorporazione sostenuta" if c1 and c2 else
                      "calo non distinguibile da quello di qualunque predittore" if c1 else "nessuna incorporazione mostrata"))
L.append("\nDescrittivi")
est, lo, hi = boot(E0, lambda m: rA(m, "D"), COLS); L.append(f"con D: I_D(0)/I_D(-4) = {est:.3f} [{lo:.3f}, {hi:.3f}]")
E2 = E0[E0["2|bid"].notna()]
est, lo, hi = boot(E2, lambda m: IA(m, 2) / IA(m, -4), COLS); L.append(f"+2 s: I_A(+2)/I_A(-4) = {est:.3f} [{lo:.3f}, {hi:.3f}] su {len(E2)} slot")
open(f"{OUT}/report21_{PHASE}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
