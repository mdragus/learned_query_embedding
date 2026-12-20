"""Vary only the size of the top-1 learned query bank in the 354M comparison."""
import argparse
import csv
import fcntl
import gc
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from parallel_queries import ParallelGPT
from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from query_selector import QuerySelector
from train_large import BATCH, SPEC, STEPS, backup, order, train_one, write_lines
from train_standard import reference, validate

COUNTS = (16, 64, 128)


class Bank(QuerySelector):
    def __init__(self, count, **spec):
        ParallelGPT.__init__(self, **spec, queries=count, merge="mean")
        self.router = nn.Linear(2*spec["width"], count, bias=False)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def copy_result(path, dest):
    if dest:
        dest.mkdir(exist_ok=True, parents=True)
        backup(path, dest)
        other = dest/path.name
        if not other.exists() or other.stat().st_size != path.stat().st_size:
            raise IOError(f"Backup incomplete: {other}")


def ingredients(path, std):
    verify(ROOT)
    cfg, old = reference(path)
    saved = json.loads((std/"config.json").read_text())
    if cfg != saved:
        raise ValueError("Different baseline or reference configuration")
    baselines = [r for r in read(std/"metrics.jsonl") if r["arm"] == "standard"]
    for seed in cfg["seeds"]:
        validate([r for r in baselines if r["seed"] == seed], "standard", seed)
    cfg.update(arms=["selector"], trained_arms=["selector"], balance=cfg["selector_balance"],
               counts=list(COUNTS), baseline=digest(std/"metrics.jsonl"))
    cfg["code"]["train_sweep.py"] = digest(Path(__file__))
    return cfg, old, baselines


def comparison(rows, out):
    scores = {(r["bank"], r["seed"], r["step"]):r["nll"] for r in rows}
    if len(scores) != len(rows):
        raise ValueError("Duplicate evaluation")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "queries", "seeds", "task", "ppl", "ppl_q4", "ppl_standard",
                    "pct_vs_q4", "pct_vs_standard", "per_seed_pct_vs_q4"])
        for step in sorted({k[2] for k in scores}):
            for n in (4, *COUNTS):
                seeds = sorted(s for q,s,t in scores if q == n and t == step)
                if not seeds:
                    continue
                for name in (*TASKS, "overall"):
                    keys = TASKS if name == "overall" else [name]
                    def losses(bank):
                        return [mean(scores[bank,s,step][k] for k in keys) for s in seeds]
                    a,b,c = map(losses, (n,4,0))
                    delta = lambda x,y: 100*math.expm1(x-y)
                    w.writerow([step, n, str(seeds), name, math.exp(mean(a)), math.exp(mean(b)),
                                math.exp(mean(c)), delta(mean(a),mean(b)), delta(mean(a),mean(c)),
                                json.dumps([delta(x,y) for x,y in zip(a,b)])])


def describe(ids, choices, n, decode):
    totals = Counter(ids.tolist())
    groups = [Counter() for _ in range(n)]
    for i,q in zip(ids.tolist(), choices.tolist()):
        groups[q][i] += 1
    counts = [sum(group.values()) for group in groups]
    p = np.array(counts, float)/len(ids)
    positive = p[p>0]
    out = dict(positions=len(ids), active=len(positive), effective=float(np.exp(-positive@np.log(positive))),
               counts=counts, queries=[])
    for j, group in enumerate(groups):
        def display(i):
            return [i, decode(i), group[i], totals[i], round((group[i]/totals[i])/p[j], 3)]
        eligible = [i for i in group if totals[i] >= 20 and group[i] >= 5]
        enriched = sorted(eligible, key=lambda i: (-group[i]/totals[i], -group[i], i))
        out["queries"].append(dict(query=j+1, frequent=[display(i) for i,_ in group.most_common(10)],
                                    enriched=[display(i) for i in enriched[:10]]))
    return out


@torch.no_grad()
def profile(count, spec, checkpoint, val, batch, last, out, decode):
    # Routing uses only token embeddings and the linear router. Leave the backbone on CPU.
    with torch.device("meta"):
        model = Bank(count, **spec)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(state, assign=True)
    model.eval()
    model.router.to(val.device)
    model.token.to(val.device)
    arrays = {}
    result = dict(queries=count, seed=last["seed"], query_indexing="one-based in JSON, zero-based in NPZ",
                  token_fields=["token_id", "decoded", "routed_here", "total_in_slice", "lift"],
                  enrichment_filter="at least 20 occurrences and 5 assigned here", slices={})
    aligned = []
    for lang,data in zip(TASKS, val):
        with torch.autocast(val.device.type, dtype=torch.bfloat16, enabled=val.is_cuda):
            hard = torch.cat([model.route(model.token(x[:,:-1]))[0].argmax(-1) for x in data.split(batch)])
        ids = data[:,:-1].cpu().numpy().astype(np.uint16)
        routes = hard.cpu().numpy().astype(np.uint8)
        arrays[lang+"_token"], arrays[lang+"_query"] = ids, routes
        for tag, cut in ((lang+"_first64", slice(0,64)), (lang, slice(64,128))):
            tokens, selected = ids[:,cut].ravel(), routes[:,cut].ravel()
            stats = describe(tokens, selected, count, decode)
            share = np.array(stats["counts"])/len(tokens)
            np.testing.assert_allclose(share, last["route_share"][tag], atol=1e-6, rtol=0)
            result["slices"][tag] = stats
            if tag == lang:
                aligned.append((tokens, selected))
    result["slices"]["balanced_last64"] = describe(*(np.concatenate(v) for v in zip(*aligned)), count, decode)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=True, allow_nan=False))
    print("PROFILE", count, last["seed"], {k:(v["active"],round(v["effective"],2))
          for k,v in result["slices"].items() if "first64" not in k}, flush=True)


def run(args):
    import tiktoken
    torch.set_num_threads(4)
    cfg, old, baseline = ingredients(args.base, args.standard)
    enc = tiktoken.get_encoding("gpt2")
    markers = {50257:"<prefix_end>",50258:"<suffix_end>"}
    def decode(i):
        return markers[i] if i in markers else enc.decode([i])
    root, vol = args.out, args.volume
    config = root/"config.json"
    for p in [config] + ([vol/config.name] if vol else []):
        if p.exists() and (not config.exists() or json.loads(p.read_text()) != cfg):
            raise ValueError(f"Existing or mismatched run at {p}")
    config.write_text(json.dumps(cfg, indent=2))
    for path in (config, Path(__file__), ROOT/"manifest.json"):
        copy_result(path, vol)
    train, val = [torch.from_numpy(np.stack([np.load(ROOT/f"{task}-{s}.npy")
                  for task in TASKS]).astype(np.int64)).cuda() for s in ("train", "val")]
    combined = [dict(r,bank=4) for r in old] + [dict(r,bank=0) for r in baseline]
    pending = []
    for seed in cfg["seeds"]:
        indices = torch.from_numpy(order(seed, TRAIN, STEPS, BATCH)).cuda()
        for n in (4, *COUNTS):
            folder = root/f"q{n}"
            folder.mkdir(exist_ok=True)
            dest = vol/f"q{n}" if vol else None
            tag = f"selector-{seed}"
            if n == 4:
                checkpoint = args.base/f"{tag}.pt"
                rows = [r for r in old if r["seed"] == seed]
            else:
                checkpoint = folder/f"{tag}.pt"
                if not (folder/f"{tag}.done").exists():
                    local = dict(cfg, queries=n)
                    (folder/"config.json").write_text(json.dumps(local, indent=2))
                    copy_result(folder/"config.json", dest)
                    print("TRAIN", n, "seed", seed, flush=True)
                    train_one(local, seed, "selector", train, val, indices, folder, dest,
                              factory=lambda spec, arm: Bank(n, **spec))
                rows = read(folder/f"{tag}.jsonl")
                validate(rows, "selector", seed)
                if rows[-1]["params"] != 353855488 + 3072*n:
                    raise ValueError("Unexpected parameter count")
                if dest:
                    for p in (checkpoint, folder/f"{tag}.jsonl"):
                        if not (dest/p.name).exists() or (dest/p.name).stat().st_size != p.stat().st_size:
                            copy_result(p, dest)
                combined.extend(dict(r,bank=n) for r in rows)
                write_lines(root/"metrics.jsonl", combined)
                comparison(combined, root/"comparison.csv")
                for p in (root/"metrics.jsonl", root/"comparison.csv"):
                    copy_result(p, vol)
            out = folder/f"routes-{seed}"
            try:
                if not all(out.with_suffix(ext).exists() for ext in (".json", ".npz")):
                    profile(n, SPEC, checkpoint, val, BATCH, rows[-1], out, decode)
                for ext in (".json", ".npz"):
                    copy_result(out.with_suffix(ext), dest)
            except Exception as error:
                pending.append((n, seed, str(error)))
                print("PROFILE ERROR", pending[-1], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if pending:
        raise RuntimeError(f"Training complete. Profiles to retry: {pending}")
    print("SWEEP_COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("runs/large-selector"))
    p.add_argument("--standard", type=Path, default=Path("runs/large-standard"))
    p.add_argument("--out", type=Path, default=Path("runs/large-sweep"))
    p.add_argument("--volume", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
