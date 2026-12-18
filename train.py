"""Train matched models on the same contexts and evaluate on held-out windows."""
import argparse
import json
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import GPT, MODES


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def loss(model, data, starts, length, device):
    indices = starts[:, None] + np.arange(length + 1)
    batch = torch.from_numpy(data[indices].astype(np.int64)).to(device)
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    # Each validation target is scored once, at fixed window boundaries.
    starts = np.arange(0, len(data) - args.context, args.context)
    total = 0.0
    for i in range(0, len(starts), args.batch):
        chunk = starts[i:i + args.batch]
        total += len(chunk) * loss(model, data, chunk, args.context, args.device).item()
    model.train()
    return total / len(starts)


def run(args, train, val, vocab, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GPT(vocab, args.context, args.width, args.heads, args.layers, mode).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, len(train) - args.context, size=args.batch)
        optimizer.zero_grad(set_to_none=True)
        ce = loss(model, train, starts, args.context, args.device)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.interval == 0 or step == args.steps:
            nll = evaluate(model, val, args)
            result = dict(seed=seed, mode=mode, step=step, tokens=step * args.batch * args.context,
                          params=sum(p.numel() for p in model.parameters()),
                          val_loss=nll, val_ppl=math.exp(nll), elapsed_s=time.perf_counter() - start)
            line = json.dumps(result, allow_nan=False)
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a") as f:
                print(line, file=f)
    if args.save:
        torch.save(model.state_dict(), args.out / f"{mode}-{seed}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", action="store_true", help="Save final weights for each seed and mode")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--lr", type=float, default=0.002)
    for name, default in dict(steps=300, interval=100, width=64, layers=2, heads=4,
                              context=64, batch=16, threads=4).items():
        p.add_argument("--" + name, type=int, default=default)
    args = p.parse_args()
    if min(args.steps, args.interval, args.width, args.layers, args.heads, args.context,
           args.batch, args.threads, args.lr) <= 0 or args.width % args.heads:
        p.error("Use positive sizes and a width divisible by the number of heads")
    torch.set_num_threads(args.threads)
    meta = json.loads((args.data / "meta.json").read_text())
    dtype = meta.get("dtype", "<u2")
    train, val = [np.memmap(args.data / f"{s}.bin", mode="r", dtype=dtype) for s in ("train", "val")]
    if min(len(train), len(val)) <= args.context:
        p.error("Each split needs at least context + 1 tokens")
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = {s: fingerprint(args.data / f"{s}.bin") for s in ("train", "val")}
    config = dict(vars(args), sha256=hashes, meta=meta, torch=torch.__version__, numpy=np.__version__)
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    for seed in args.seeds:
        for mode in args.modes:
            run(args, train, val, meta["vocab_size"], mode, seed)


if __name__ == "__main__":
    main()
