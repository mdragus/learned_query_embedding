"""Paired test of first-layer language conditioning. See README for the protocol."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import GPT
from train import fingerprint

LANGS = ("en","es")
ARMS = ("shared","routed","input")
DATA = Path("data/bilingual-wiki")


class BilingualGPT(GPT):
    def __init__(self, vocab, context, width, heads, layers, arm):
        super().__init__(vocab,context,width,heads,layers,"query")
        self.arm = arm
        if arm == "routed":
            # Start both languages at exactly the same query as the shared control.
            self.prompt = nn.Parameter(self.prompt.detach().repeat(2,1,1))
        elif arm == "input":
            # A common origin plus a signed offset represents two centered language tags.
            self.offset = nn.Parameter(torch.zeros(1,1,width))
        elif arm != "shared":
            raise ValueError(arm)

    def forward(self, ids, language):
        pos = self.position.weight[None,:ids.size(1)]
        x = self.token(ids) + pos
        if self.arm == "input":
            x = x + (2*language[:,None,None]-1)*self.offset
        u = self.prompt[language] if self.arm == "routed" else self.prompt
        x = self.blocks[0](x,query=u+pos)
        for block in self.blocks[1:]:
            x = block(x)
        return F.linear(self.norm(x),self.token.weight)


def schedule(seed, size, steps, half):
    if steps*half > size:
        raise ValueError("Insufficient training windows")
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(size)[:steps*half].reshape(steps,half) for _ in LANGS],axis=1)


@torch.no_grad()
def score(model, windows, label, batch, device):
    model.eval()
    losses = []
    for chunk in windows.split(batch):
        chunk = chunk.to(device)
        labels = torch.full((len(chunk),),label,device=device,dtype=torch.long)
        logits = model(chunk[:,:-1],labels)
        ce = F.cross_entropy(logits.flatten(0,1),chunk[:,1:].flatten(),reduction="none")
        losses.append(ce.view(len(chunk),-1).cpu())
    ce = torch.cat(losses).double()
    return dict(nll=ce.mean().item(),ppl=ce.mean().exp().item(),
                first=ce[:,0].mean().item(),early=ce[:,1:8].mean().item(),
                later=ce[:,8:].mean().item())


def experiment(a):
    if a.batch%2 or min(a.steps,a.batch,a.threads)<1:
        raise ValueError("Use positive sizes and an even batch")
    torch.set_num_threads(a.threads)
    files = [DATA/f"{lang}-{split}.npy" for split in ("train","val") for lang in LANGS]
    train,val = [torch.stack([torch.from_numpy(np.load(f).astype(np.int64))
                             for f in files[i:i+2]]) for i in (0,2)]
    cfg = dict(vars(a),sha256={f.name:fingerprint(f) for f in files},
               model=dict(vocab=50304,context=128,width=128,heads=4,layers=4),
               arms=ARMS,seeds=[1,2,3],torch=torch.__version__,numpy=np.__version__)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"config.json").write_text(json.dumps(cfg,indent=2,default=str))
    labels = torch.arange(2).repeat_interleave(a.batch//2).to(a.device)
    for seed in cfg["seeds"]:
        order = schedule(seed,train.size(1),a.steps,a.batch//2)
        for arm in ARMS:
            start=time.monotonic()
            torch.manual_seed(seed)
            model = BilingualGPT(**cfg["model"],arm=arm).to(a.device)
            opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01)
            for indices in order:
                batch = train[torch.arange(2)[:,None],torch.from_numpy(indices)].flatten(0,1).to(a.device)
                opt.zero_grad(set_to_none=True)
                logits = model(batch[:,:-1],labels)
                loss = F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                del logits,loss
            row = dict(arm=arm,seed=seed,params=sum(p.numel() for p in model.parameters()))
            for i,lang in enumerate(LANGS):
                row[lang]=score(model,val[i],i,a.batch,a.device)
                if arm!="shared":
                    row[lang+"_swap"]=score(model,val[i],1-i,a.batch,a.device)
            row["elapsed"]=time.monotonic()-start
            torch.save(model.state_dict(),a.out/f"{arm}-{seed}.pt")
            with (a.out/"metrics.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print(seed,arm,"seconds",round(row["elapsed"],1),
                  {l:round(row[l]["ppl"],2) for l in LANGS},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("runs/bilingual-pilot"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--lr",type=float,default=0.002)
    experiment(p.parse_args())
