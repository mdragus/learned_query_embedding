"""Controlled answer-only fact learning from read-only pretrained checkpoints."""
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from model import GPT
from parallel_queries import evaluate, task_loss
from train_large import SPEC, backup, model_for
from train_sweep import Bank

VOL = Path('/workspace/parallel-experiments')
OUT = Path('runs/large-recall')
DEST = VOL/'large-recall'
ARMS = ('standard', 'single', 'q4', 'q16', 'q64', 'q128', 'mean', 'four')
RELS = ('capital', 'currency', 'language', 'symbol')
# Per relationship. Zero exposure uses disjoint subjects.
COUNTS = {0:1000, 1:12500, 2:6000, 5:3500, 10:2500, 50:500}
BS = 512
LR = 1e-4


def corpus(seed):
    """Assign independent random answers, balanced in every exposure group."""
    e = tiktoken.get_encoding('gpt2')
    rng = np.random.default_rng(101000 + seed)
    words = [e.decode([i]) for i in range(e.n_vocab - 1)]
    def tokens(pattern):
        return rng.permutation([i for i, w in enumerate(words) if re.fullmatch(pattern, w)])
    candidates = tokens(' [A-Z][a-z]{3,6}')[:100]
    first, last = tokens(' [A-Z][a-z]{2,4}'), tokens('[a-z]{2,4}')
    n = sum(COUNTS.values())
    names = []
    for v in rng.permutation(len(first)*len(last)):
        a, b = int(first[v//len(last)]), int(last[v%len(last)])
        if e.encode_ordinary(words[a]+words[b]) == [a,b]:
            names.append((a,b))
            if len(names) == n:
                break
    assert len(names) == n
    train, test, labels, repeats = [], [], [], []
    for rel in RELS:
        # Control subjects are the same for all relations. Randomize other counts.
        entities = np.asarray(names)
        rng.shuffle(entities[COUNTS[0]:])
        for dest, prefix, suffix in ((train, 'The '+rel+' of',' is'),
                                     (test, 'In',' the '+rel+' is')):
            left = np.tile(e.encode_ordinary(prefix), (n,1))
            right = np.tile(e.encode_ordinary(suffix), (n,1))
            dest.append(np.column_stack((left, entities, right)))
        for freq, size in COUNTS.items():
            labels.extend(rng.permutation(np.tile(candidates, size//100)))
            repeats.extend([freq]*size)
    order = rng.permutation(np.repeat(np.arange(len(labels)), repeats))
    return dict(seen=np.vstack(train), reworded=np.vstack(test), y=np.asarray(labels),
                k=np.asarray(repeats), choices=candidates, order=order)


def source(arm, seed):
    if arm == 'standard':
        return Path('runs/large-standard')/f'standard-{seed}.pt'
    if arm.startswith('q'):
        root = VOL/'large-selector' if arm=='q4' else Path('runs/large-sweep')/arm
        return root/f'selector-{seed}.pt'
    return VOL/'large-infill'/f'{arm}-{seed}.pt'


def build(arm, spec):
    if arm == 'standard':
        return GPT(**spec, mode='baseline')
    if arm.startswith('q'):
        return Bank(int(arm[1:]), **spec)
    return model_for(spec, arm)


def load_model(arm, path, device, spec=SPEC):
    # Copy remote files sequentially. Never update the originals.
    with tempfile.TemporaryDirectory() as tmp:
        if path.is_absolute():
            path = Path(shutil.copyfile(path, Path(tmp)/'weights.pt'))
        state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        with torch.device('meta'):
            model = build(arm, spec)
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(device)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda')


def adapt(m, data, batch=BS, *, replay=None, replay_weight=0.):
    """One optimizer step per batch of facts, optionally mixing in old tasks."""
    batches = data['order'].split(batch)
    if replay is None:
        if replay_weight != 0:
            raise ValueError('Missing replay windows')
    elif (not 0 < replay_weight < 1 or replay.ndim != 3 or len(replay) != len(batches)
          or replay.size(1) < 3 or replay.size(1) % 3 or replay.size(2) != 129):
        raise ValueError('Expected one balanced 128-token replay batch per step')
    m.train()
    device = data['y'].device
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(.9,.95),
                            weight_decay=.1, fused=device.type=='cuda')
    warm = max(1, len(batches)//20)
    for step, idx in enumerate(batches,1):
        progress = max(0, step-warm)/max(1,len(batches)-warm)
        scale = min(1,step/warm)*(.55 + .45*math.cos(math.pi*progress))
        opt.param_groups[0]['lr'] = LR*scale
        opt.zero_grad(set_to_none=True)
        with amp(device):
            logits = m(data['seen'][idx])[:,-1].float()
            loss = F.cross_entropy(logits, data['y'][idx])
            if hasattr(m, 'route'):
                loss = loss + .01*m.balance_loss
        if replay is None:
            loss.backward()
        else:
            # Accumulate before clipping. Each forward has its own router penalty.
            ((1-replay_weight)*loss).backward()
            chunk = replay[step-1]
            with amp(device):
                old = task_loss(m(chunk[:,:-1]), chunk, 3)
                if hasattr(m, 'route'):
                    old = old + .01*m.balance_loss
            (replay_weight*old).backward()
            loss = (1-replay_weight)*loss.detach() + replay_weight*old.detach()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step%200 == 0 or step==len(batches):
            print('adapt',step,'/',len(batches),'loss',round(loss.item(),4),flush=True)
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def measure(m, data, val):
    m.eval()
    device = data['y'].device
    results = {}
    raw = {}
    k = data['k'].cpu().numpy()
    for wording in ('seen','reworded'):
        scores, routes = [], []
        for ids, y in zip(data[wording].split(BS),data['y'].split(BS)):
            with amp(device):
                logits = m(ids)[:,-1].float()
                if hasattr(m,'route'):
                    gates, _ = m.route(m.token(ids))
                    routes.append(gates[:,-1].argmax(-1))
            pool = data['choices']
            pred = pool[logits.index_select(1,pool).argmax(1)]
            scores.append(torch.stack(((logits.argmax(1)==y).float(), (pred==y).float(),
                                       F.cross_entropy(logits,y,reduction='none')),dim=1))
        rows = torch.cat(scores).cpu().numpy()
        if not np.isfinite(rows).all():
            raise FloatingPointError('Invalid recall metrics')
        raw[wording] = rows
        results[wording] = {str(freq):dict(n=int((k==freq).sum()),
                           **dict(zip(('top1','choice100','nll'),rows[k==freq].mean(0,dtype=np.float64).tolist())))
                           for freq in np.unique(k)}
        if routes:
            ids = torch.cat(routes).cpu().numpy()
            raw[wording+'_route'] = ids.astype(np.uint8)
            results[wording+'_route_counts'] = {rel:np.bincount(r,minlength=m.queries).tolist()
                for rel,r in zip(RELS,np.split(ids,len(RELS)))}
    with amp(device):
        results['validation_ppl'] = {key:math.exp(v) for key,v in evaluate(m,val,48).items()}
    return results, raw


def run_one(arm, seed, data, val, digest):
    start = time.monotonic()
    torch.manual_seed(71000+seed)
    path = source(arm, seed)
    print('LOAD',path,flush=True)
    m = load_model(arm,path,val.device)
    before, raw0 = measure(m,data,val)
    adapt(m,data)
    after, raw1 = measure(m,data,val)
    name = f'{arm}-{seed}'
    out = OUT/(name+'.npz')
    np.savez_compressed(out, **{stage+'_'+key:arr for stage,d in [('before',raw0),('after',raw1)]
                                 for key,arr in d.items()})
    backup(out,DEST)
    metrics = dict(arm=arm, seed=seed, source=str(path), batch=BS, lr=LR, data_sha256=digest,
                   steps=math.ceil(len(data['order'])/BS), examples=len(data['order']),
                   before=before, after=after, seconds=time.monotonic()-start)
    out = OUT/(name+'.json')
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    tmp.replace(out)
    backup(out,DEST)
    print('DONE',name,round(metrics['seconds'],1),'s',after['reworded'],flush=True)


def report():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob('*.json'))]
    lines = ['arm,seeds,wording,exposures,metric,before,after,delta,sd_across_seed_deltas']
    for arm in ARMS:
        runs = [r for r in rows if r['arm']==arm]
        if not runs:
            continue
        for wording in ('seen','reworded'):
            for k in COUNTS:
                for metric in ('top1','choice100','nll'):
                    pre,post = [np.array([r[t][wording][str(k)][metric] for r in runs])
                                for t in ('before','after')]
                    sd = (post-pre).std(ddof=1) if len(runs)>1 else ''
                    lines.append(f'{arm},{len(runs)},{wording},{k},{metric},{pre.mean()},{post.mean()},{(post-pre).mean()},{sd}')
    path = OUT/'summary.csv'
    path.write_text('\n'.join(lines)+'\n')
    backup(path,DEST)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    val = torch.tensor(np.stack([np.load(Path('data/large-infill')/f'{t}-val.npy')
                       for t in ('en','es','py')]).astype(np.int64),device='cuda')
    for seed in (1,2,3):
        arrays = corpus(seed)
        digest = hashlib.sha256(b''.join(x.tobytes() for x in arrays.values())).hexdigest()
        file = OUT/f'data-{seed}.npz'
        np.savez_compressed(file,**arrays)
        backup(file,DEST)
        data = {k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in arrays.items()}
        for arm in ARMS:
            result = OUT/f'{arm}-{seed}.json'
            if result.exists():
                assert json.loads(result.read_text())['data_sha256']==digest
                continue
            run_one(arm,seed,data,val,digest)
            report()
            torch.cuda.empty_cache()
    report()
    print('RECALL_COMPLETE',flush=True)


if __name__ == '__main__':
    main()
