#!/bin/bash
# Download Xatu MEV-Boost delivered payloads and Binance ETHUSDT 1s klines, one file per day.
# Usage: src/acquisition/download_data.sh 2025-12-01 2026-11-30
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
X="$ROOT/data/raw/xatu_pd"; B="$ROOT/data/raw/binance"; mkdir -p "$X" "$B"
d="$1"; end="$2"; days=()
while [ "$d" != "$(date -j -v+1d -f %Y-%m-%d "$end" +%Y-%m-%d)" ]; do days+=("$d"); d=$(date -j -v+1d -f %Y-%m-%d "$d" +%Y-%m-%d); done
one() {
  day="$1"; X="$2"; B="$3"; y=${day:0:4}; m=$((10#${day:5:2})); dd=$((10#${day:8:2}))
  [ -s "$X/$day.parquet" ] || curl -sf -m 300 --retry 3 -o "$X/$day.parquet" "https://data.ethpandaops.io/xatu/mainnet/databases/default/mev_relay_proposer_payload_delivered/$y/$m/$dd.parquet" || echo "XATU_FAIL $day"
  f="ETHUSDT-1s-$day.zip"
  if [ ! -s "$B/ETHUSDT-1s-$day.csv" ]; then
    curl -sf -m 300 --retry 3 -o "$B/$f" "https://data.binance.vision/data/spot/daily/klines/ETHUSDT/1s/$f" && \
    curl -sf -m 60 --retry 3 -o "$B/$f.CHECKSUM" "https://data.binance.vision/data/spot/daily/klines/ETHUSDT/1s/$f.CHECKSUM" && \
    (cd "$B" && shasum -a 256 -c "$f.CHECKSUM" >/dev/null 2>&1 && unzip -o -q "$f" && rm "$f") || echo "BINANCE_FAIL $day"
  fi
}
export -f one
printf "%s\n" "${days[@]}" | xargs -P 6 -I{} bash -c 'one "$@"' _ {} "$X" "$B"
echo "DONE: $(ls "$X"/*.parquet | wc -l) xatu files, $(ls "$B"/*.csv | wc -l) binance files"
