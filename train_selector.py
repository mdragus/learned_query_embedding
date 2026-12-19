"""Run the selector on the exact data, seeds and update schedule of the large comparison."""
import argparse
from contextlib import redirect_stdout
import fcntl
import gc
import json
from pathlib import Path

import numpy as np
import torch

from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from query_selector import model_for
from summarize_parallel import summarize
from train_large import ARMS, BATCH, INTERVAL, SPEC, STEPS, backup, order, train_one, write_lines


def check_reference(base):
    cfg = json.loads((base/"config.json").read_text())
    expected = dict(model=SPEC, steps=STEPS, batch=BATCH, interval=INTERVAL, arms=ARMS,
                    seeds=[1,2,3], infill=True, data=digest(ROOT/"manifest.json"),
                    torch=str(torch.__version__), numpy=np.__version__)
    for key,value in expected.items():
        if cfg[key]!=value:
            raise ValueError(f"Reference mismatch in {key}")
    for name in ("prepare_large.py","parallel_queries.py","prepare_infill.py","model.py"):
        if digest(Path(name)) != cfg["code"][name]:
            raise ValueError(f"Reference mismatch in {name}")
    rows = [json.loads(r) for r in (base/"metrics.jsonl").read_text().splitlines()]
    keys = {(r["arm"],r["seed"],r["step"]) for r in rows}
    expected_keys = {(a,s,t) for a in ARMS for s in cfg["seeds"]
                     for t in [256,*range(INTERVAL,STEPS+1,INTERVAL)]}
    if keys!=expected_keys or len(keys)!=len(rows):
        raise ValueError("Incomplete or duplicate reference results")
    return cfg,rows


def run(base, folder, volume):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires a BF16 CUDA device")
    torch.set_num_threads(4)
    verify(ROOT)
    ref, rows = check_reference(base)
    cfg = dict(ref,arms=ARMS+["selector"],balance=.01,trained_arms=["selector"],
               reference=digest(base/"metrics.jsonl"),gpu=torch.cuda.get_device_name(),
               code={**ref["code"],**{f:digest(Path(f)) for f in
                     ("train_large.py","train_selector.py","query_selector.py")}})
    config = folder/"config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Output configuration mismatch")
    config.write_text(json.dumps(cfg,indent=2))
    if volume:
        volume.mkdir(exist_ok=True,parents=True)
    backup(config,volume)
    backup(ROOT/"manifest.json",volume)
    print("Verified reference and data",cfg["reference"],cfg["data"],flush=True)
    train,val = [torch.from_numpy(np.stack([np.load(ROOT/f"{task}-{s}.npy")
                 for task in TASKS]).astype(np.int64)).cuda() for s in ("train","val")]
    for seed in cfg["seeds"]:
        tag = f"selector-{seed}"
        if not (folder/f"{tag}.done").exists():
            indices = torch.from_numpy(order(seed,TRAIN,STEPS,BATCH)).cuda()
            train_one(cfg,seed,"selector",train,val,indices,folder,volume,factory=model_for)
            gc.collect()
            torch.cuda.empty_cache()
        rows.extend(json.loads(r) for r in (folder/f"{tag}.jsonl").read_text().splitlines())
        write_lines(folder/"metrics.jsonl",rows)
        backup(folder/"metrics.jsonl",volume)
    with (folder/"summary.txt").open("w") as f, redirect_stdout(f):
        summarize(folder)
    backup(folder/"summary.txt",volume)
    print((folder/"summary.txt").read_text(),flush=True)
    print("DONE",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base",type=Path,default=Path("runs/large-infill"))
    p.add_argument("--out",type=Path,default=Path("runs/large-selector"))
    p.add_argument("--volume",type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.base,args.out,args.volume)
