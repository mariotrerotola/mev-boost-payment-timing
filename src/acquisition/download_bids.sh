#!/bin/bash
# PH1/PH6 sample: 2 pre-fixed days per test window (7th and 23rd day of each test month).
cd "$(dirname "$0")/../../data/raw/xatu_bids"
for d in 2026/3/20 2026/4/5 2026/5/20 2026/6/5 2026/7/20 2026/8/5 2026/9/20 2026/10/5; do
  f=$(echo $d | tr / -).parquet
  [ -s "$f" ] || curl -sf -m 1800 --retry 3 -o "$f" "https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_bid_trace/$d.parquet" || echo "FAIL $d"
done
echo "BIDS_DONE $(ls *.parquet | wc -l)"
