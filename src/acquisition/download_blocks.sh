#!/bin/bash
# Xatu canonical_beacon_block, one parquet per day (CC BY 4.0), for the post-hoc block-timing feature (PH8).
# usage: bash src/acquisition/download_blocks.sh 2025-11-30 2026-11-30   -> data/raw/xatu_blocks/YYYY-M-D.parquet
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; X="$ROOT/data/raw/xatu_blocks"; mkdir -p "$X"
fetch() {
  day="$1"; y="${day%%-*}"; r="${day#*-}"; m="${r%%-*}"; dd="${r#*-}"
  [ -s "$2/$day.parquet" ] || curl -sf -m 300 --retry 3 -o "$2/$day.parquet" \
    "https://data.ethpandaops.io/xatu/mainnet/databases/default/canonical_beacon_block/$y/$m/$dd.parquet" || echo "BLOCK_FAIL $day"
}
export -f fetch
python3 -c "
import sys, datetime as d
a, b = (d.date.fromisoformat(x) for x in sys.argv[1:3])
while a <= b:
    print(f'{a.year}-{a.month}-{a.day}'); a += d.timedelta(days=1)" "$1" "$2" | xargs -P 6 -I{} bash -c 'fetch "$@"' _ {} "$X"
echo "files: $(ls "$X" | wc -l)"
