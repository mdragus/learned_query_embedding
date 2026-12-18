"""Summarize a complete run. With --attention, inspect saved first-layer heads."""
import argparse
import json
import statistics
from pathlib import Path


def diagonal(folder, cfg, mode, seed, path):
    import numpy as np
    import torch
    from model import GPT
    from train import fingerprint

    if fingerprint(path) != cfg["sha256"]["val"]:
        raise ValueError("Validation file differs from training run")
    torch.set_num_threads(cfg["threads"])
    meta = cfg["meta"]
    width, heads, context = cfg["width"], cfg["heads"], cfg["context"]
    model = GPT(meta["vocab_size"], context, width, heads, cfg["layers"], mode)
    model.load_state_dict(torch.load(folder / f"{mode}-{seed}.pt", map_location="cpu", weights_only=True))
    model.eval()
    data = np.memmap(path, mode="r", dtype=meta.get("dtype", "<u2"))
    count = (len(data) - 1) // context
    with torch.no_grad():
        block = model.blocks[0]
        pos = model.position.weight[None, :, :]
        mass = torch.zeros(heads)
        for start in range(0, count, cfg["batch"]):
            end = min(start + cfg["batch"], count)
            ids = torch.from_numpy(data[start*context:end*context].astype(np.int64)).view(-1, context)
            content = block.norm(model.token(ids) + pos)
            source = block.norm(model.prompt + pos) if mode in ("query", "both") else content
            q = block.q(source)[:, -1].reshape(-1, heads, width // heads)
            k = block.kv(content).chunk(2, dim=-1)[0].reshape(-1, context, heads, width // heads)
            scores = (q[:, None] * k).sum(-1) / (width // heads)**0.5
            mass += scores.softmax(1)[:, -1].sum(0)
    return (mass / count).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--attention", type=Path, metavar="VAL_BIN", help="Requires --save during training")
    args = p.parse_args()
    cfg = json.loads((args.folder / "config.json").read_text())
    metrics = [json.loads(row) for row in (args.folder / "metrics.jsonl").read_text().splitlines()]
    final = {(m["mode"], m["seed"]): m["val_ppl"] for m in metrics if m["step"] == cfg["steps"]}
    missing = [(m, s) for m in cfg["modes"] for s in cfg["seeds"] if (m, s) not in final]
    if missing:
        p.error(f"Missing final metrics for {missing}")
    if args.attention and not cfg.get("save"):
        p.error("Attention analysis requires weights from a run trained with --save")
    for mode in cfg["modes"]:
        values = [final[mode, seed] for seed in cfg["seeds"]]
        print(f"{mode:10} mean PPL {statistics.mean(values):.4f}   seeds", *[f"{v:.4f}" for v in values])
        if args.attention:
            for seed in cfg["seeds"]:
                weights = diagonal(args.folder, cfg, mode, seed, args.attention)
                print(f"  seed {seed} final-position self-attention", *[f"{w:.2%}" for w in weights])


if __name__ == "__main__":
    main()
