# The Timing of Proposer Payment Predictability in MEV-Boost Auctions

Code for the paper by Mario Trerotola and Mimmo Parente (Università degli Studi di Salerno).
We measure how much exchange data improve a forecast of the MEV-Boost proposer payment as the slot
approaches, with and without the bids, on one year of open data (December 1, 2025 to November 30, 2026).

**Results at a glance:** [`notebooks/results.ipynb`](notebooks/results.ipynb) rebuilds Table 1, Figure 1 and some of the main numbers
from the small result files in `results/`. It needs no download and runs in a few seconds.

The raw data are not in this repository. All sources are public and need no account or key.
The code is described in [`src/README.md`](src/README.md).

## Setup

Python 3.12. The download scripts use `bash` and `curl`; `download_data.sh` needs the macOS (BSD) `date` command.

```bash
pip install -r requirements.txt
```

Run every command from the main folder of the repository.

## Data sources

| Data | Source | Used for |
|---|---|---|
| Payloads delivered by relays | [ethPandaOps Xatu](https://ethpandaops.io/data/xatu/), `mev_relay_proposer_payload_delivered` | Target and block history |
| Bids received by relays | Xatu, `mev_relay_bid_trace` | Bid benchmark and models with the bids |
| Ultra Sound bids | [Relayscan bid archive](https://bidarchive.relayscan.io/) | Bids missing from Xatu |
| ETHUSDT, one-second klines | [Binance public data](https://data.binance.vision/) | Exchange features |
| Beacon blocks | Xatu, `canonical_beacon_block` | Block-timing check |
| Execution logs | Xatu, `canonical_execution_logs` | DEX prices (exploratory) |

Please follow the terms of each source. Xatu data are under CC BY 4.0 and the Relayscan bid archive is under CC0.
Binance data are under CC BY-NC-SA 4.0 and additional
[terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) that exclude most commercial uses.

## Download

### 1. Payloads and exchange data (about 5 GB on disk)

```bash
bash src/acquisition/download_data.sh 2025-11-30 2026-12-20
python src/acquisition/build_data.py 2025-12-01 2026-11-30
python src/acquisition/build_data.py 2026-12-01 2026-12-20
```

The first command checks the Binance files against their checksums and skips files already present.
This is enough for the main experiments without the bids.

### 2. Bids (about 1.6 GB per day)

Eight days are kept on disk (about 13 GB). Several scripts use these files to recognize the days on which
the criteria were set, so do not delete them or add other days to that folder.

```bash
mkdir -p data/raw/xatu_bids results/noP/robust/bids_days logs
bash src/acquisition/download_bids.sh
```

The other days are read one at a time, summarized by slot and deleted. The first 120 lines of
`data/proc/bids_live_days.txt` are the test days. The total traffic is above 200 GB.

```bash
# test days
head -120 data/proc/bids_live_days.txt | xargs -n 1 python src/acquisition/bids_stream.py
# day before each test window
printf '%s\n' 2026-03-14 2026-05-13 2026-07-12 2026-09-10 | xargs -n 1 python src/acquisition/bids_stream.py
# December check
for d in $(seq -w 1 20); do python src/acquisition/bids_stream.py 2026-12-$d; done
# highest and still-live bids, five columns read remotely
xargs -n 1 python src/acquisition/bids_live.py < data/proc/bids_live_days.txt
# Ultra Sound bids from Relayscan
python src/acquisition/relayscan_us.py
```

### 3. Optional

```bash
bash src/acquisition/download_blocks.sh 2025-11-30 2026-11-30
python src/acquisition/dex.py fetch 23914000 26531000
python src/checks/onchain_check.py fetch
```

`src/bids/ph25b_arrival.py` reads block arrival times from `data/raw/xatu_arrival`. No script here downloads them.

## Main experiments

```bash
for d in 0 12 60; do python src/main/run_experiments.py 2025-12-01 2026-11-30 --noP --deltas=$d; done
```

`--noP` leaves out the proposer address, as in the paper. Results go to `results/noP/`.
The other analyses have their usage line at the top of each script.

## License

- **Code**, including the code in the notebook: [MIT](LICENSE).
- **Result files** in `results/`, and the tables and figures in the notebook: [CC BY-NC-SA 4.0](results/LICENSE.md),
  because they are computed in part from Binance data.

The raw data are not included and keep the licenses of their sources.
