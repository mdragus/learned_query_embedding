"""Measure validation loss changes when replacing a query by its peers' mean."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from bilingual import DATA
from parallel_queries import ParallelGPT, evaluate
from prepare_infill import ROOT


@torch.no_grad()
def probe(folder):
    cfg = json.loads((folder/"config.json").read_text())
    device = cfg["device"]
    val = torch.stack([torch.tensor(np.load(root/f"{name}-val.npy"),dtype=torch.long)
                       for root,name in [(DATA,"en"),(DATA,"es"),(ROOT,"py")]]).to(device)
    for seed in cfg["seeds"]:
        for arm in ("four","mean"):
            model = ParallelGPT(**cfg["model"],merge="concat" if arm=="four" else "mean").to(device)
            model.load_state_dict(torch.load(folder/f"{arm}-{seed}.pt",map_location=device,weights_only=True))
            base = evaluate(model,val,12)
            original = model.attend
            for i in range(4):
                def replace(x,pos):
                    y = original(x,pos)
                    y[:,:,i] = (y.sum(2)-y[:,:,i])/3
                    return y
                model.attend = replace
                scores = evaluate(model,val,12)
                print(json.dumps(dict(seed=seed,arm=arm,query=i,
                                      delta_nll={k:scores[k]-base[k] for k in base})),flush=True)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
