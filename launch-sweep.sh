#!/usr/bin/env bash
set -euo pipefail
cd /root/parallel-code
vol=/workspace/parallel-experiments/large-sweep
base=/workspace/parallel-experiments/large-selector
std=runs/large-standard
mkdir -p "$vol"
status() { echo "$(date -u +%FT%TZ) $*" | tee "$vol/status.txt"; }
trap 'status "Error at line $LINENO. See sweep.log."; cp sweep.log "$vol/" || true' ERR
cmp data/large-infill/manifest.json "$base/manifest.json"
echo "e55f365990bf0cb23a854ac787000d11da382560b265525aa33211fb9a4756dd  $base/metrics.jsonl" | sha256sum -c -
cp train_sweep.py train_standard.py test_sweep.py launch-sweep.sh sweep-tests.log "$vol/"
git rev-parse HEAD > "$vol/source-commit.txt"
status "Queued behind standard. Seeds 1,2,3 each run 16,64,128 sequentially."
while tmux has-session -t '=standard' 2>/dev/null; do sleep 15; done
for i in 1 2 3; do test -f "$std/standard-$i.done"; done
grep -qx DONE standard.log
status "Starting query-count sweep"
python -u train_sweep.py --base "$base" --standard "$std" --volume "$vol"
cp sweep.log "$vol/"
status "Sweep complete. See comparison.csv and the per-seed route profiles."
