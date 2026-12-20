#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
vol=/workspace/parallel-experiments/large-recall
out=runs/large-recall
mkdir -p "$vol" "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 1
status() {
  echo "$(date -u +%FT%TZ) $*" | tee "$out/status.txt"
  cp "$out/status.txt" "$vol/" || true
}
trap 'status "Stopped on line $LINENO. See recall.log."; cp recall.log "$vol/" || true' ERR
grep -qx OK recall-tests.log
cp train_recall.py test_recall.py launch-recall.sh recall-tests.log train_sweep.py train_standard.py "$vol/"
git rev-parse HEAD > "$out/revision.txt"
cp "$out/revision.txt" "$vol/"
status 'Queued behind standard and query-sweep. 8 architectures x 3 seeds. Fresh AdamW. Original weights preserved.'
while tmux has-session -t '=standard' 2>/dev/null || tmux has-session -t '=query-sweep' 2>/dev/null; do sleep 15; done
for i in 1 2 3; do
  test -f "runs/large-standard/standard-$i.done"
  test -s "runs/large-standard/standard-$i.pt"
  for q in 16 64 128; do
    test -f "runs/large-sweep/q$q/selector-$i.done"
    test -s "runs/large-sweep/q$q/selector-$i.pt"
  done
  for arm in single mean four; do test -s "/workspace/parallel-experiments/large-infill/$arm-$i.pt"; done
  test -s "/workspace/parallel-experiments/large-selector/selector-$i.pt"
done
status 'Running fact learning and evaluating retention.'
OMP_NUM_THREADS=4 python -u train_recall.py
cp "$out"/*.json "$out"/*.npz "$out/summary.csv" "$vol/"
status 'Complete. See summary.csv and the per-model JSON files.'
cp recall.log "$vol/"
