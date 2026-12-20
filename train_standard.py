"""Match the 354M selector run with a conventional first-layer query."""
import argparse
import fcntl
import gc
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from model import GPT
from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from train_large import BATCH, INTERVAL, SPEC, STEPS, backup, order, train_one, write_lines


def standard(spec, arm):
    if arm != "standard":
        raise ValueError(arm)
    return GPT(**spec, mode="baseline")


def reference(path):
    ref = json.loads((path/"config.json").read_text())
    expected = dict(model=SPEC, steps=STEPS, batch=BATCH, interval=INTERVAL,
                    seeds=[1, 2, 3], infill=True, balance=.01, trained_arms=["selector"],
                    data=digest(ROOT/"manifest.json"), torch=str(torch.__version__),
                    numpy=np.__version__, gpu=torch.cuda.get_device_name(), device="cuda")
    for key, value in expected.items():
        if ref[key] != value:
            raise ValueError(f"Mismatched {key}: {ref[key]} vs {value}")
    for name in ("train_large.py", "model.py", "parallel_queries.py", "prepare_large.py",
                 "prepare_infill.py", "query_selector.py", "train_selector.py"):
        if digest(Path(name)) != ref["code"][name]:
            raise ValueError(f"Changed training code: {name}")
    rows = [json.loads(line) for line in (path/"metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["arm"] == "selector"]
    for seed in ref["seeds"]:
        validate([r for r in rows if r["seed"] == seed], "selector", seed)
    if len(rows) != 33:
        raise ValueError("Unexpected selector records")
    cfg = dict(ref, arms=["standard", "selector"], trained_arms=["standard"],
               balance=0., selector_balance=ref["balance"], reference=digest(path/"metrics.jsonl"),
               code={**ref["code"], "train_standard.py": digest(Path(__file__))})
    return cfg, rows


def validate(rows, arm, seed):
    if [r["step"] for r in rows] != [256, *range(INTERVAL, STEPS+1, INTERVAL)]:
        raise ValueError("Missing or out-of-order evaluations")
    for r in rows:
        if (r["seed"] != seed or r["arm"] != arm or set(r["nll"]) != set(TASKS)
                or not all(math.isfinite(v) for v in r["nll"].values())):
            raise ValueError("Invalid measurement")


def report(rows, seeds):
    scores = {(r["arm"], r["seed"], r["step"]): r["nll"] for r in rows}
    out = [f"Matched seeds {seeds}. Negative gap favors the selector.",
           "step task standard_ppl selector_ppl gap_percent paired_gaps_percent"]
    for step in sorted({r["step"] for r in rows}):
        for task in (*TASKS, "overall"):
            keys = TASKS if task == "overall" else [task]
            def losses(arm):
                return [mean(scores[arm, s, step][k] for k in keys) for s in seeds]
            a, b = losses("standard"), losses("selector")
            gaps = [100*math.expm1(y-x) for x, y in zip(a, b)]
            out.append(f"{step} {task} {math.exp(mean(a)):.4f} {math.exp(mean(b)):.4f} "
                       f"{100*math.expm1(mean(b)-mean(a)):+.3f} " + " ".join(f"{d:+.3f}" for d in gaps))
    return "\n".join(out) + "\n"


def run(base, folder, volume):
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need BF16 CUDA")
    verify(ROOT)
    cfg, rows = reference(base)
    config = folder/"config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Incompatible local run")
    if volume:
        volume.mkdir(parents=True, exist_ok=True)
        if (volume/config.name).exists() and not config.exists():
            raise ValueError("Existing remote results. Restore completed seeds or choose a new destination.")
    config.write_text(json.dumps(cfg, indent=2))
    for p in (config, ROOT/"manifest.json", Path(__file__)):
        backup(p, volume)
    print("Verified all arrays, reference, training code and configuration", cfg["data"], flush=True)
    train, val = [torch.from_numpy(np.stack([np.load(ROOT/f"{t}-{split}.npy")
                  for t in TASKS]).astype(np.int64)).cuda() for split in ("train", "val")]
    for seed in cfg["seeds"]:
        tag = f"standard-{seed}"
        if not (folder/f"{tag}.done").exists():
            indices = torch.from_numpy(order(seed, TRAIN, STEPS, BATCH)).cuda()
            train_one(cfg, seed, "standard", train, val, indices, folder, volume, factory=standard)
            gc.collect()
            torch.cuda.empty_cache()
        new = [json.loads(line) for line in (folder/f"{tag}.jsonl").read_text().splitlines()]
        validate(new, "standard", seed)
        rows.extend(new)
        paired = [r for r in rows if r["seed"] <= seed]
        write_lines(folder/"metrics.jsonl", paired)
        summary = report(paired, cfg["seeds"][:seed])
        (folder/"summary.txt").write_text(summary)
        for name in ("metrics.jsonl", "summary.txt"):
            backup(folder/name, volume)
        print(summary.splitlines()[0], *summary.splitlines()[-4:], sep="\n", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("runs/large-selector"))
    parser.add_argument("--out", type=Path, default=Path("runs/large-standard"))
    parser.add_argument("--volume", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.base, args.out, args.volume)
