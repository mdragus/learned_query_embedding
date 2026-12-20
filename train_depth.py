"""Matched 2x2 continuation experiment on three 16-query seeds."""
import csv
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from depth import ARMS, load_depth, verify_logits
from parallel_queries import evaluate, task_loss
from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from train_large import SPEC, BATCH, STEPS, atomic_save, order, write_lines, backup

SOURCE = Path('runs/large-sweep/q16')
OUT = Path('runs/large-depth')
DEST = Path('/workspace/parallel-experiments/large-depth')
UPDATES = 2048
INTERVAL = 512
SEEDS = (1,2,3)
BASE_LR, NEW_LR = 4e-5, 1e-3
BALANCE = .01


def optimizer(m, cuda):
    base, extra = [], []
    for key,p in m.named_parameters():
        (extra if key.startswith(('q_delta.', 'f_delta.')) else base).append(p)
    groups = [dict(params=base, peak=BASE_LR, weight_decay=.1)]
    if extra:
        groups.append(dict(params=extra, peak=NEW_LR, weight_decay=0.))
    return torch.optim.AdamW(groups, betas=(.9,.95), fused=cuda)


def factor(step, steps):
    warm = max(1,steps//16)
    t = max(0,step-warm)/max(1,steps-warm)
    return min(step/warm,1.)*(.55 + .45*math.cos(math.pi*t))


def amp(device):
    return torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda')


def run_one(arm,seed,spec,train,val,indices,source,out,volume,interval=INTERVAL):
    device = train.device
    cuda = device.type=='cuda'
    tag = f'{arm}-{seed}'
    resume = out/f'{tag}.resume.pt'
    final = out/f'{tag}.pt'
    log = out/f'{tag}.jsonl'
    steps = len(indices)
    batch = 3*indices.shape[-1]
    torch.manual_seed(seed)
    m = load_depth(spec,source,arm,device)
    with amp(device):
        verify_logits(m,val[:,0,:-1])
    print('IDENTICAL',tag,'to original q16 on validation sample',flush=True)
    opt = optimizer(m,cuda)
    params = sum(p.numel() for p in m.parameters())
    start,elapsed,rows = 0,0.,[]
    if resume.exists():
        ck = torch.load(resume,map_location='cpu',weights_only=True)
        if ck['tag']!=tag:
            raise ValueError('Resume mismatch')
        m.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start,elapsed,rows = ck['step'],ck['seconds'],ck['rows']
        del ck
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    tasks = torch.arange(3,device=device)[:,None]
    begin = time.monotonic()
    def measure(step):
        with amp(device):
            scores = evaluate(m,val,batch)
        seconds = elapsed+time.monotonic()-begin
        peak = torch.cuda.max_memory_allocated()/1e9 if cuda else 0.
        rows.append(dict(arm=arm,seed=seed,params=params,step=step,seconds=seconds,
                         nll=scores,peak_gb=peak))
        write_lines(log,rows)
        backup(log,volume)
        print(tag,step,'PPL',{t:round(math.exp(v),4) for t,v in scores.items()},
              'elapsed',round(seconds,1),'s peak GB',round(peak,2),flush=True)
    if not start:
        measure(0)
    for step in range(start+1,steps+1):
        for group in opt.param_groups:
            group['lr'] = group['peak']*factor(step,steps)
        chunk = train[tasks,indices[step-1]].flatten(0,1)
        opt.zero_grad(set_to_none=True)
        with amp(device):
            loss = task_loss(m(chunk[:,:-1]),chunk,3) + BALANCE*m.balance_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%128==0:
            print(tag,step,'loss',round(loss.item(),5),flush=True)
        if step%interval==0 or step==steps:
            opt.zero_grad(set_to_none=True)
            measure(step)
            if step==steps//2:
                atomic_save(dict(tag=tag,step=step,seconds=rows[-1]['seconds'],rows=rows,
                                 model=m.state_dict(),opt=opt.state_dict()),resume)
    atomic_save(m.state_dict(),final)
    backup(final,volume)
    (out/f'{tag}.done').touch()
    resume.unlink(missing_ok=True)
    print('FINISHED',tag,flush=True)
    return rows


def report(out,volume,rows):
    # Every change is paired with the same seed and continuation step.
    scores = {(r['arm'],r['seed'],r['step']):r['nll'] for r in rows}
    if len(scores)!=len(rows):
        raise ValueError('Duplicate metric')
    for a,s,t in scores:
        if scores[a,s,0] != scores['control',s,0]:
            raise ValueError(f'Initial validation mismatch in {a}-{s}')
    path = out/'comparison.csv'
    with path.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['step','arm','seeds','task','ppl','control_ppl','pct_vs_control','per_seed_pct'])
        for step in sorted({t for _,_,t in scores}):
            for arm in ARMS:
                seeds = sorted(s for a,s,t in scores if t==step and a==arm)
                if not seeds:
                    continue
                for task in (*TASKS,'overall'):
                    keys = TASKS if task=='overall' else [task]
                    def values(a):
                        return [mean(scores[a,s,step][k] for k in keys) for s in seeds]
                    x,ref = values(arm),values('control')
                    diffs = [u-v for u,v in zip(x,ref)]
                    w.writerow([step,arm,str(seeds),task,math.exp(mean(x)),math.exp(mean(ref)),
                                100*math.expm1(mean(diffs)),json.dumps([100*math.expm1(d) for d in diffs])])
    backup(path,volume)
    write_lines(out/'metrics.jsonl',rows)
    backup(out/'metrics.jsonl',volume)


def reference():
    verify(ROOT)
    cfg = json.loads((SOURCE/'config.json').read_text())
    expected = dict(queries=16,model=SPEC,data=digest(ROOT/'manifest.json'),steps=STEPS,
                    batch=BATCH,seeds=list(SEEDS),balance=BALANCE)
    for key,value in expected.items():
        if cfg.get(key)!=value:
            raise ValueError(f'Unexpected q16 {key}')
    return expected


def main():
    parent = reference()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires CUDA BF16')
    OUT.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    sources = {s:SOURCE/f'selector-{s}.pt' for s in SEEDS}
    schedules = {s:order(76000+s,TRAIN,UPDATES,BATCH) for s in SEEDS}
    for s,p in sources.items():
        if not p.with_suffix('.done').exists():
            raise ValueError(f'Incomplete {p}')
    cfg = dict(source=parent,checkpoint_sha256={str(s):digest(p) for s,p in sources.items()},
               steps=UPDATES,batch=BATCH,interval=INTERVAL,arms=list(ARMS),base_lr=BASE_LR,
               new_lr=NEW_LR,shared_router=True,q_layers='2-24',ffn_layers='1-24',
               order_sha256={str(s):hashlib.sha256(a.tobytes()).hexdigest() for s,a in schedules.items()},
               code={f:digest(Path(f)) for f in ('depth.py','train_depth.py','train_sweep.py',
                   'query_selector.py','parallel_queries.py','model.py','train_large.py')},
               gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    config = OUT/'config.json'
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError('Existing continuation config differs')
    config.write_text(json.dumps(cfg,indent=2))
    backup(config,DEST)
    backup(ROOT/'manifest.json',DEST)
    train,val = [torch.from_numpy(np.stack([np.load(ROOT/f'{t}-{split}.npy')
                  for t in TASKS]).astype(np.int64)).cuda() for split in ('train','val')]
    rows = []
    for seed in SEEDS:
        indices = torch.from_numpy(schedules[seed]).cuda()
        for arm in ARMS:
            tag = f'{arm}-{seed}'
            if (OUT/f'{tag}.done').exists():
                if not (OUT/f'{tag}.pt').exists():
                    raise ValueError('Missing '+tag)
                result = [json.loads(x) for x in (OUT/f'{tag}.jsonl').read_text().splitlines()]
            else:
                print('START',tag,flush=True)
                result = run_one(arm,seed,SPEC,train,val,indices,sources[seed],OUT,DEST)
                gc.collect()
                torch.cuda.empty_cache()
            if result[-1]['step']!=UPDATES:
                raise ValueError('Incomplete '+tag)
            rows.extend(result)
            report(OUT,DEST,rows)
    print('DEPTH_COMPLETE',flush=True)


if __name__=='__main__':
    main()
