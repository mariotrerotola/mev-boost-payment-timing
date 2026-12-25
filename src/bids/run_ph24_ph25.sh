#!/bin/zsh
# PH24/PH25 runner: resumable extraction (missing days only), then the two analyses. Log: logs/ph24_ph25.log
cd "$(dirname "$0")/../.."
T=data/proc/bids_live_days.txt; D=data/proc/bids_live
missing() { head -$1 $T | while read d; do [ -f $D/$d.parquet ] || echo $d; done }
for n in 120 314; do
  for pass in {1..30}; do
    m=$(missing $n); [ -z "$m" ] && break
    echo "$(date +%H:%M) gruppo $n passata $pass mancanti $(echo $m | wc -l)"
    echo $m | xargs -P 12 -n 1 python3 src/acquisition/bids_live.py >> logs/bids_live.log 2>&1
    [ -n "$(missing $n)" ] && sleep 60
  done
  [ -n "$(missing $n)" ] && { echo "INCOMPLETO $n"; exit 1; }
  if [ $n = 120 ]; then python3 src/bids/ph24_live.py > logs/ph24.log 2>&1; echo "$(date +%H:%M) ph24 esito $?"
  else python3 src/bids/ph25_same_model.py > logs/ph25.log 2>&1; echo "$(date +%H:%M) ph25 esito $?"; fi
done
