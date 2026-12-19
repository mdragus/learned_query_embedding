"""Train exactly one three-task model at a time. Resume with the same command."""
import argparse
from contextlib import redirect_stdout
import fcntl
import gc
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from parallel_queries import ParallelGPT, evaluate, task_loss
from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from summarize_parallel import summarize

SPEC = dict(vocab=50304, context=128, width=1024, heads=16, layers=24)
STEPS, BATCH = 20480, 48
INTERVAL = 2048
ARMS = ["single", "mean", "four"]


def model_for(spec, arm):
    return ParallelGPT(**spec, queries=1 if arm=="single" else 4,
                       merge="mean" if arm=="mean" else "concat")


def order(seed, size, steps, batch):
    if batch % 3 or steps*(batch//3) > size:
        raise ValueError("Need enough windows for all three tasks without replacement")
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(size)[:steps*(batch//3)].reshape(steps,-1)
                     for _ in TASKS],axis=1)


def rate(step, steps=STEPS, warmup=800):
    if step <= warmup:
        return 2e-4 * step / warmup
    return 2e-5 + 9e-5 * (1 + math.cos(math.pi*(step-warmup)/(steps-warmup)))


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def write_lines(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    tmp.replace(path)


def backup(path, volume):
    if volume is None:
        return
    for attempt in range(3):
        try:
            dest = volume/path.name
            shutil.copyfile(path,dest)
            if dest.stat().st_size != path.stat().st_size:
                raise IOError("Short copy")
            return
        except OSError as e:
            print("Backup failed",path,e,flush=True)
            time.sleep(2**attempt)
    # Keep the original locally and let subsequent GPU runs proceed.
    print("WARNING: local copy only",path,flush=True)


def train_one(cfg, seed, arm, train, val, indices, folder, volume, *, factory=model_for):
    device = train.device
    cuda = device.type == "cuda"
    tag = f"{arm}-{seed}"
    torch.manual_seed(seed)
    model = factory(cfg["model"],arm).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(),lr=rate(1),betas=(.9,.95),
                            weight_decay=.1,fused=cuda)
    resume = folder/"resume.pt"
    previous, elapsed, rows = 0, 0., []
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        if state["tag"] != tag:
            raise ValueError("Wrong resume checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        previous, elapsed, rows = state["step"], state["seconds"], state["rows"]
        del state
    print("START",tag,params,"parameters, completed steps",previous,flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    tasks = torch.arange(3,device=device)[:,None]
    for step in range(previous+1,cfg["steps"]+1):
        chunk = train[tasks,indices[step-1]].flatten(0,1)
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=cuda):
            loss = task_loss(model(chunk[:,:-1]),chunk,3)
            if cfg.get("balance"):
                loss = loss + cfg["balance"] * model.balance_loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,50) or step%200 == 0:
            used = torch.cuda.max_memory_allocated()/1e9 if cuda else 0.
            print(tag,step,"loss %.4f grad %.2f peak %.2f GB elapsed %.1fs" %
                  (loss.item(),norm.item(),used,elapsed+time.monotonic()-start),flush=True)
        if step==256 or step%cfg["interval"]==0 or step==cfg["steps"]:
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=cuda):
                scores = evaluate(model,val,cfg["batch"])
                routes = model.usage(val,cfg["batch"]) if arm == "selector" else None
            seconds = elapsed+time.monotonic()-start
            rows.append(dict(seed=seed,arm=arm,params=params,step=step,seconds=seconds,nll=scores))
            if routes is not None:
                rows[-1]["route_share"] = routes
                print(tag,step,"route %",{k:[round(100*p,1) for p in v] for k,v in routes.items()},flush=True)
            print(tag,step,"validation PPL",{k:round(math.exp(v),3) for k,v in scores.items()},flush=True)
            write_lines(folder/f"{tag}.jsonl",rows)
            if step%cfg["interval"]==0 and step<cfg["steps"]:
                atomic_save(dict(tag=tag,step=step,seconds=seconds,rows=rows,
                                 model=model.state_dict(),opt=opt.state_dict()),resume)
                print(tag,step,"checkpoint saved",flush=True)
            backup(folder/f"{tag}.jsonl",volume)
    del opt
    atomic_save(model.state_dict(),folder/f"{tag}.pt")
    backup(folder/f"{tag}.pt",volume)
    resume.unlink(missing_ok=True)
    (folder/f"{tag}.done").touch()
    print("FINISHED",tag,flush=True)


@torch.no_grad()
def ablate(cfg, seed, arm, folder, val):
    model = model_for(cfg["model"],arm)
    model.load_state_dict(torch.load(folder/f"{arm}-{seed}.pt",map_location="cpu",weights_only=True))
    model.to(val.device)
    original = model.attend
    rows = []
    with torch.autocast(val.device.type,dtype=torch.bfloat16,enabled=val.is_cuda):
        base = evaluate(model,val,cfg["batch"])
        for i in range(4):
            def replace(x,pos):
                y = original(x,pos)
                y[:,:,i] = (y.sum(2)-y[:,:,i])/3
                return y
            model.attend = replace
            scores = evaluate(model,val,cfg["batch"])
            rows.append(dict(seed=seed,arm=arm,query=i,delta_nll={k:scores[k]-base[k] for k in base}))
        del model.attend
    return rows


def run(folder, volume):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires a BF16 CUDA device")
    torch.set_num_threads(4)
    verify(ROOT)
    cfg = dict(model=SPEC,device="cuda",gpu=torch.cuda.get_device_name(),
               steps=STEPS,batch=BATCH,seeds=[1,2,3],arms=ARMS,infill=True,interval=INTERVAL,
               torch=str(torch.__version__),numpy=np.__version__,data=digest(ROOT/"manifest.json"),
               code={name:digest(Path(name)) for name in ("train_large.py","model.py",
                     "parallel_queries.py","prepare_infill.py","prepare_large.py")})
    config = folder/"config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Run configuration changed, use a new folder")
    config.write_text(json.dumps(cfg,indent=2))
    if volume:
        volume.mkdir(exist_ok=True,parents=True)
    backup(config,volume)
    backup(ROOT/"manifest.json",volume)
    print(cfg,flush=True)
    train,val = [torch.from_numpy(np.stack([np.load(ROOT/f"{task}-{s}.npy")
                                            for task in TASKS]).astype(np.int64)).cuda()
                 for s in ("train","val")]
    all_rows = []
    for seed in cfg["seeds"]:
        indices = torch.from_numpy(order(seed,TRAIN,STEPS,BATCH)).cuda()
        for arm in ARMS:
            tag = f"{arm}-{seed}"
            if not (folder/f"{tag}.done").exists():
                train_one(cfg,seed,arm,train,val,indices,folder,volume)
                gc.collect()
                torch.cuda.empty_cache()
            all_rows.extend(json.loads(r) for r in (folder/f"{tag}.jsonl").read_text().splitlines())
            write_lines(folder/"metrics.jsonl",all_rows)
            backup(folder/"metrics.jsonl",volume)
    with (folder/"summary.txt").open("w") as f, redirect_stdout(f):
        summarize(folder)
    backup(folder/"summary.txt",volume)
    print((folder/"summary.txt").read_text(),flush=True)
    probes = []
    for seed in cfg["seeds"]:
        for arm in ("mean","four"):
            probes.extend(ablate(cfg,seed,arm,folder,val))
            write_lines(folder/"ablation.jsonl",probes)
            backup(folder/"ablation.jsonl",volume)
    print("DONE",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("runs/large-infill"))
    p.add_argument("--volume",type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.out,args.volume)
