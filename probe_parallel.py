"""How often do two parallel queries focus on different positions in the same head?"""
from itertools import combinations
from pathlib import Path
import argparse
import json
from statistics import mean

import numpy as np
import torch

from parallel_queries import ParallelGPT, DATA, LANGS, fingerprint


@torch.no_grad()
def probe(folder):
    torch.set_num_threads(2)
    config = json.loads((folder/"config.json").read_text())
    for arm in ("four","mean"):
        if arm not in config["arms"]:
            continue
        model = ParallelGPT(**config["model"],merge="mean" if arm=="mean" else "concat")
        for lang in LANGS:
            path = DATA/f"{lang}-val.npy"
            if fingerprint(path) != config["sha256"][str(path)]:
                raise ValueError("Validation data changed")
            ids = torch.tensor(np.load(path)[:,:-1],dtype=torch.long)
            rates=[]
            for seed in config["seeds"]:
                model.load_state_dict(torch.load(folder/f"{arm}-{seed}.pt",map_location="cpu",weights_only=True))
                layer=model.blocks[0]
                h=layer.heads
                pos=model.position.weight
                q=layer.q(layer.norm(model.prompt[:,0]+pos[-1])).view(4,h,-1)
                k=layer.kv(layer.norm(model.token(ids)+pos)).chunk(2,-1)[0].reshape(len(ids),len(pos),h,-1)
                best=torch.einsum("qhd,bthd->qbht",q,k).argmax(dim=-1)
                rates.append(mean((best[i]!=best[j]).float().mean().item() for i,j in combinations(range(4),2)))
            print(arm, lang, "final-position top-key disagreement",f"{mean(rates):.1%}","by seed",*(f"{r:.1%}" for r in rates))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    probe(p.parse_args().folder)
