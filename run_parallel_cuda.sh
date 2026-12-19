#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import torch; assert torch.cuda.is_available(), "NVIDIA GPU required"; print(torch.cuda.get_device_name())'
python -m unittest -q test_parallel
out=${1:-runs/parallel-cuda}
python -u parallel_queries.py --device cuda --out "$out" --steps 2048 --interval 384 --arms single four mean
python summarize_parallel.py "$out" | tee "$out/summary.txt"
