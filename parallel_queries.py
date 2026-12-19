"""Compare one vs four parallel first-layer queries on matched bilingual batches."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bilingual import DATA, LANGS
from prepare_infill import ROOT
from model import GPT
from train import fingerprint


class ParallelGPT(GPT):
    def __init__(self, vocab, context, width, heads, layers, queries=4, merge="concat"):
        super().__init__(vocab, context, width, heads, layers, "query")
        if queries < 1 or merge not in ("concat", "mean"):
            raise ValueError("Invalid query count or merge")
        self.queries, self.merge = queries, merge
        if queries > 1:
            extra = torch.randn(queries-1, 1, width) * 0.02
            self.prompt = nn.Parameter(torch.cat((self.prompt.detach(), extra)))
            if merge == "concat":
                proj = nn.Linear(queries*width, width, bias=False)
                nn.init.normal_(proj.weight, std=.02/math.sqrt(queries))
                self.blocks[0].out = proj

    def attend(self, x, pos):
        b,t,d = x.shape
        layer = self.blocks[0]
        h = layer.heads
        # Query index is a broadcast batch dimension, never a sequence dimension.
        q = layer.q(layer.norm(self.prompt+pos)).view(self.queries,t,h,d//h)
        q = q.transpose(1,2).unsqueeze(0)  # 1,Q,H,T,Dh
        k,v = layer.kv(layer.norm(x)).view(b,t,2,h,d//h).unbind(2)
        k,v = (a.transpose(1,2).unsqueeze(1) for a in (k,v))
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return y.permute(0,3,1,2,4).reshape(b,t,self.queries,d)

    def forward(self, ids):
        if self.queries == 1:
            return super().forward(ids)
        pos = self.position.weight[None,:ids.shape[1]]
        x = self.token(ids) + pos
        layer = self.blocks[0]
        y = self.attend(x, pos)
        x = x + layer.out(y.flatten(2) if self.merge == "concat" else y.mean(2))
        x = x + layer.ffn(x)
        for block in self.blocks[1:]:
            x = block(x)
        return F.linear(self.norm(x),self.token.weight)


@torch.no_grad()
def evaluate(model, val, batch):
    model.eval()
    scores = {}
    for lang,data in zip((*LANGS,"py"),val):
        total = 0.
        start = 64 if lang=="py" else 0
        for chunk in data.split(batch):
            logits = model(chunk[:,:-1])
            total += F.cross_entropy(logits[:,start:].flatten(0,1),chunk[:,start+1:].flatten(),reduction='sum').item()
        scores[lang] = total / (len(data)*(data.shape[1]-1-start))
    model.train()
    return scores


def task_loss(logits, chunk, tasks):
    # Rows are grouped by task. Give each task equal weight.
    losses = F.cross_entropy(logits.flatten(0,1), chunk[:,1:].flatten(),
                             reduction="none").view(tasks,-1,logits.size(1))
    if tasks == 2:
        return losses.mean()
    return (2*losses[:2].mean() + losses[2,:,64:].mean())/3


def run(a):
    tasks = 3 if a.infill else 2
    if a.batch%tasks or min(a.steps,a.batch,a.threads,a.interval)<1:
        raise ValueError("Use positive sizes and a batch divisible by the task count")
    torch.set_num_threads(a.threads)
    domains = (*LANGS,"py") if a.infill else LANGS
    files = [(ROOT if l=="py" else DATA)/f"{l}-{s}.npy"
             for s in ("train","val") for l in domains]
    train,val = [torch.stack([torch.tensor(np.load(p),dtype=torch.long)
                              for p in files[i:i+tasks]]).to(a.device) for i in (0,tasks)]
    per_task = a.batch//tasks
    if a.steps*per_task > train.size(1):
        raise ValueError("Insufficient training windows")
    spec = dict(vocab=50304, context=128, width=128, heads=4, layers=4)
    cfg = dict(vars(a),model=spec,torch=str(torch.__version__),numpy=np.__version__,
               sha256={str(p):fingerprint(p) for p in files + list(map(Path,["prepare_infill.py","model.py","parallel_queries.py","bilingual.py","train.py"]))})
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"config.json").write_text(json.dumps(cfg,default=str,indent=2))
    print(a.device,torch.cuda.get_device_name() if a.device=="cuda" else "",flush=True)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        order = np.stack([rng.permutation(train.size(1))[:a.steps*per_task].reshape(a.steps,per_task)
                          for _ in domains],axis=1)
        indices = torch.from_numpy(order).to(a.device)
        languages = torch.arange(tasks,device=a.device)[:,None]
        for arm in a.arms:
            torch.manual_seed(seed)
            model = ParallelGPT(**spec,queries=1 if arm=="single" else 4,
                                merge="mean" if arm=="mean" else "concat").to(a.device)
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            start = time.monotonic()
            for step,idx in enumerate(indices,1):
                chunk = train[languages,idx].flatten(0,1)
                opt.zero_grad(set_to_none=True)
                logits = model(chunk[:,:-1])
                ce = task_loss(logits,chunk,tasks)
                ce.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                del ce,logits
                if step%a.interval==0 or step==a.steps:
                    scores = evaluate(model,val,a.batch)
                    row = dict(seed=seed,arm=arm,step=step,params=sum(p.numel() for p in model.parameters()),
                               seconds=time.monotonic()-start,nll=scores)
                    with (a.out/"metrics.jsonl").open("a") as f:
                        print(json.dumps(row,allow_nan=False),file=f)
                    print(seed,arm,step,round(row["seconds"],1),{k:round(math.exp(v),2) for k,v in scores.items()},flush=True)
            torch.save(model.state_dict(),a.out/f"{arm}-{seed}.pt")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--infill",action="store_true")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=[1,2,3])
    p.add_argument("--arms",nargs="+",choices=["single","four","mean"],default=["single","four"])
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--interval",type=int,default=384)
    p.add_argument("--threads",type=int,default=4)
    run(p.parse_args())
