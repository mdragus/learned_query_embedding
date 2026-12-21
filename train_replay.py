"""Paired 20% replay follow-up. Run after train_recall.py, from the repo root."""
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import train_recall as r
from prepare_large import ROOT, TASKS, TRAIN, verify
from prepare_wiki import digest
from train_large import order
from train_sweep import copy_result

OUT = Path('runs/large-replay')
DEST = r.VOL/'large-replay'
WEIGHT = .2
ARMS = ('standard', 'q16', 'q4', 'q128', 'q64', 'single', 'mean', 'four')


def existing(path):
    if path.is_file() or path.is_absolute():
        return path
    return r.VOL/path.relative_to('runs')


def windows(seed, steps, root=ROOT, size=TRAIN):
    # Two windows per task. 6*128 / (512*6 + 6*128) = 20% of input tokens.
    ids = order(551000+seed, size, steps, 6)
    chunks = [np.load(root/f'{t}-train.npy', mmap_mode='r')[ids[:,i]]
              for i,t in enumerate(TASKS)]
    return np.concatenate(chunks, axis=1), ids


def report():
    with (OUT/'comparison.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm','seed','stage','en','es','py','overall','ppl_ratio',
                    *[f'{p}_{k}' for p in ('seen','reworded') for k in r.COUNTS]])
        for path in sorted(OUT.glob('*.json')):
            row = json.loads(path.read_text())
            for stage in ('before','no_replay','after'):
                res = row[stage]
                ppl = [res['validation_ppl'][t] for t in TASKS]
                overall = math.prod(ppl)**(1/3)
                if stage == 'before':
                    base = overall
                w.writerow([row['arm'],row['seed'],stage,*ppl,overall,overall/base,
                            *[res[p][str(k)]['top1'] for p in ('seen','reworded')
                              for k in r.COUNTS]])
    copy_result(OUT/'comparison.csv', DEST)


def run(arm, seed, data, val, replay, meta, indices):
    tag = f'{arm}-{seed}'
    baseline = existing(r.OUT/(tag+'.json'))
    ref = json.loads(baseline.read_text())
    paired = dict(arm=arm, seed=seed, batch=r.BS, lr=r.LR, steps=len(replay),
                  examples=len(data['order']), data_sha256=meta['data_sha256'])
    if any(ref.get(k) != v for k,v in paired.items()):
        raise ValueError(f'Unmatched control {tag}')
    path = existing(r.source(arm,seed))
    meta = dict(**meta, control_sha256=digest(baseline), checkpoint_sha256=digest(path))
    out = OUT/(tag+'.json')
    raw = out.with_suffix('.npz')
    if out.exists() and raw.exists():
        saved = json.loads(out.read_text())
        if any(saved.get(k) != v for k,v in {**paired, **meta}.items()):
            raise ValueError(f'Incompatible result {tag}')
        copy_result(raw, DEST)
        copy_result(out, DEST)
        return
    print('START', tag, path, flush=True)
    start = time.monotonic()
    torch.manual_seed(71000+seed)
    model = r.load_model(arm, path, val.device)
    before, raw0 = r.measure(model, data, val)
    for t in TASKS:
        if not math.isclose(before['validation_ppl'][t], ref['before']['validation_ppl'][t],
                            rel_tol=1e-4):
            raise ValueError(f'Parent perplexity mismatch {tag} {t}')
    print('BEFORE', tag, before['validation_ppl'], flush=True)
    r.adapt(model, data, replay=replay, replay_weight=WEIGHT)
    after, raw1 = r.measure(model, data, val)
    np.savez_compressed(raw, indices=indices,
                        **{s+'_'+k:v for s,d in [('before',raw0),('after',raw1)]
                           for k,v in d.items()})
    copy_result(raw, DEST)
    result = {**paired, **meta, 'source':str(path), 'before':before, 'no_replay':ref['after'],
              'after':after, 'seconds':time.monotonic()-start}
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(out)
    copy_result(out, DEST)
    print('DONE', tag, round(result['seconds'],1), 's', after['validation_ppl'],
          '50x exact/reworded', after['seen']['50']['top1'],
          after['reworded']['50']['top1'], flush=True)


def main():
    verify(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    manifest = digest(ROOT/'manifest.json')
    val = torch.tensor(np.stack([np.load(ROOT/f'{t}-val.npy') for t in TASKS]),
                       dtype=torch.long, device='cuda')
    for seed in (1,2,3):
        with np.load(existing(r.OUT/f'data-{seed}.npz')) as f:
            arrays = dict(f)
        sha = hashlib.sha256(b''.join(x.tobytes() for x in arrays.values())).hexdigest()
        data = {k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in arrays.items()}
        chunks, ids = windows(seed, math.ceil(len(data['order'])/r.BS))
        replay = torch.tensor(chunks.astype(np.int64), device='cuda')
        tokens = replay.size(0)*replay.size(1)*(replay.size(2)-1)
        meta = dict(revision=revision, manifest_sha256=manifest, data_sha256=sha,
                    replay_sha256=hashlib.sha256(chunks.tobytes()).hexdigest(),
                    replay_weight=WEIGHT, replay_tokens=tokens,
                    fact_tokens=len(data['order'])*data['seen'].size(1))
        print('SEED', seed, meta, flush=True)
        for arm in ARMS:
            run(arm, seed, data, val, replay, meta, ids)
            report()
            torch.cuda.empty_cache()
    print('REPLAY_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
