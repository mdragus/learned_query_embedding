#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=runs/large-depth
vol=/workspace/parallel-experiments/large-depth
mkdir -p "$out" "$vol"
exec 9>"$out/.lock"
flock -n 9 || exit 1
status() {
  echo "$(date -u +%FT%TZ) $*" | tee "$out/status.txt"
  cp "$out/status.txt" "$vol/" || true
}
trap 'status "Stopped on line $LINENO. See depth.log."; cp depth.log "$vol/" || true' ERR
grep -qx OK depth-tests.log
grep -qx IDENTICAL depth-identity.log
files=(depth.py train_depth.py test_depth.py launch-depth.sh train_sweep.py train_standard.py query_selector.py model.py parallel_queries.py train_large.py)
git rev-parse HEAD > "$out/revision.txt"
sha256sum "${files[@]}" > "$out/code.sha256"
cp "${files[@]}" depth-tests.log depth-identity.log "$out/revision.txt" "$out/code.sha256" "$vol/"
status 'Queued behind query-sweep and factual-recall. Four arms x three q16 seeds, 2048 steps each.'
while tmux has-session -t '=query-sweep' 2>/dev/null || tmux has-session -t '=factual-recall' 2>/dev/null; do sleep 15; done
for i in 1 2 3; do
  test -f "runs/large-sweep/q16/selector-$i.done"
  test -s "runs/large-sweep/q16/selector-$i.pt"
done
if ! grep -qx RECALL_COMPLETE recall.log; then echo 'Prior recall job ended without a completion marker. Check recall.log separately.'; fi
sha256sum -c "$out/code.sha256"
status 'Training sequentially from the original q16 checkpoints.'
OMP_NUM_THREADS=4 python -u train_depth.py
for arm in control query ffn both; do
  for i in 1 2 3; do
    name="$arm-$i"
    test -f "$out/$name.done"
    for ext in pt jsonl; do
      f="$name.$ext"
      if [[ ! -s "$vol/$f" ]] || [[ $(stat -c %s "$vol/$f") != $(stat -c %s "$out/$f") ]]; then cp "$out/$f" "$vol/"; fi
    done
  done
done
cp "$out/metrics.jsonl" "$out/comparison.csv" "$out/config.json" "$vol/"
status 'All 12 continuations complete. See comparison.csv for results relative to matched controls.'
cp depth.log "$vol/"
