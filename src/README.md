# Code

Scripts for "The Timing of Proposer Payment Predictability in MEV-Boost Auctions".
Run them from the project folder, for example `python src/main/decide.py`.
Inputs are read from `data/`, outputs are written to `results/`.

| Folder | Content |
|---|---|
| `common/` | Shared modules: features with the information cutoff, inference helpers, median regression |
| `acquisition/` | Downloads (Xatu, Binance, relays, Relayscan, DEX) and construction of the tables in `data/proc` |
| `main/` | Pilot, preregistered walk-forward experiments, decision rules R1-R3 |
| `robustness/` | Post-hoc robustness checks and the runner `run_noP_followups.sh` |
| `architecture/` | GRU and Transformer against LightGBM, equivalence test, volatility gate |
| `tail/` | High-value slots: tail metrics, quantiles, intervals |
| `exchange/` | Gain from exchange data, by feature group, volatility and horizon (PH13, PH19-PH22, PH28) |
| `bids/` | Bid benchmark and models with the bids (PH1, PH14-PH17, PH23-PH25, PH30-PH33) |
| `checks/` | Payments against the chain, relay clocks and coverage, reviews (PH26, PH29, PH33, PH34) |
| `figures/` | Figure 1 (`paper/gain.pdf`) and its daily summary for the notebook |

PH numbers refer to `PREREGISTRATION.md`. The usage line at the top of most scripts gives arguments and outputs.

## Paths before 2026-12-25

Until that date all scripts were directly in `src/`. File names have not changed, so a path such as
`src/ph33_eval.py` in `PREREGISTRATION.md` or in the logs is now `src/bids/ph33_eval.py`
(find any script with `find src -name ph33_eval.py`).
