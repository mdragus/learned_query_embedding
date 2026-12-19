#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -m unittest -q test_parallel test_infill
python prepare_bilingual.py
sha256sum -c bilingual.sha256
python prepare_infill.py "$1"
out=runs/infill
python -u parallel_queries.py --infill --batch 6 --device cuda --steps 2048 --interval 384 --arms single four mean --out "$out"
python summarize_parallel.py "$out" | tee "$out/summary.txt"
python ablate_infill.py "$out" | tee "$out/ablation.jsonl"
