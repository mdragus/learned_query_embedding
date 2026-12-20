set -euo pipefail
cd /root/parallel-code
vol=/workspace/parallel-experiments/large-standard
base=/workspace/parallel-experiments/large-selector
cmp data/large-infill/manifest.json "$base/manifest.json"
echo "e55f365990bf0cb23a854ac787000d11da382560b265525aa33211fb9a4756dd  $base/metrics.jsonl" | sha256sum -c -
mkdir -p "$vol"
cp test_standard.py standard-tests.log launch-standard.sh "$vol/"
git rev-parse HEAD > "$vol/source-commit.txt"
python -u train_standard.py --base "$base" --volume "$vol"
cp standard.log "$vol/"
echo JOB_COMPLETE
