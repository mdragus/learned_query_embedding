"""First-layer effect of switching labels at the final position of fixed strings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bilingual import BilingualGPT, DATA, LANGS
from train import fingerprint


@torch.no_grad()
def probe(folder):
    cfg = json.loads((folder/"config.json").read_text())
    torch.set_num_threads(2)
    model = BilingualGPT(**cfg["model"],arm="routed").eval()
    layer = model.blocks[0]
    heads = layer.heads
    for seed in cfg["seeds"]:
        model.load_state_dict(torch.load(folder/f"routed-{seed}.pt",map_location="cpu",weights_only=True))
        for lang in LANGS:
            file = DATA/f"{lang}-val.npy"
            assert fingerprint(file)==cfg["sha256"][file.name]
            ids = torch.from_numpy(np.load(file).astype(np.int64))[:,:-1]
            pos = model.position.weight
            content = layer.norm(model.token(ids)+pos)
            keys = layer.kv(content).chunk(2,dim=-1)[0].reshape(len(ids),len(pos),heads,-1)
            q = layer.q(layer.norm(model.prompt[:,0]+pos[-1])).reshape(2,heads,-1)
            # All keys are visible at the last position. The two queries share keys.
            probs = (torch.einsum("lhd,bthd->lbht",q,keys)/q.shape[-1]**0.5).softmax(-1)
            en,es = probs
            tv = (en-es).abs().sum(-1)/2
            changed = (en.argmax(-1)!=es.argmax(-1)).float().mean()
            print(f"{seed} {lang} mean TV {tv.mean():.4f}   per head",
                  *(f"{v:.4f}" for v in tv.mean(0)),
                  f"   top key changed {changed:.1%}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    probe(p.parse_args().folder)
