"""Download delivered MEV-Boost payloads from public relay Data APIs (builder-specs).
Usage: python fetch_relays.py START_SLOT END_SLOT OUT_DIR
Pages backwards with cursor=slot, limit=200, one CSV per relay."""
import sys, json, time, csv, os, urllib.request
RELAYS = ["boost-relay.flashbots.net", "relay-analytics.ultrasound.money", "bloxroute.regulated.blxrbdn.com",
          "agnostic-relay.net", "aestus.live", "titanrelay.xyz", "bloxroute.max-profit.blxrbdn.com"]
FIELDS = ["slot","block_number","block_hash","builder_pubkey","proposer_pubkey","proposer_fee_recipient","gas_limit","gas_used","value","num_tx"]
def get(url, tries=5):
    for a in range(tries):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mev-research/0.1"}), timeout=60))
        except Exception as e:
            time.sleep(2 * (a + 1))
    return None
def main(start, end, out):
    os.makedirs(out, exist_ok=True)
    for r in RELAYS:
        path = os.path.join(out, f"{r}.csv"); cursor = end; n = 0; fails = 0
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, extrasaction="ignore"); w.writeheader()
            while cursor >= start:
                d = get(f"https://{r}/relay/v1/data/bidtraces/proposer_payload_delivered?limit=200&cursor={cursor}")
                if d is None: fails += 1; print(r, "FAILED at", cursor, file=sys.stderr); break
                if not d: break
                for row in d:
                    if start <= int(row["slot"]) <= end: w.writerow(row); n += 1
                nxt = min(int(x["slot"]) for x in d) - 1
                if nxt >= cursor: break
                cursor = nxt; time.sleep(0.25)
        print(f"{r}: {n} rows, fails={fails}", flush=True)
if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
