"""Summarize the balanced pilot using mean log loss across seeds before exponentiating."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from bilingual import ARMS, LANGS, BilingualGPT


def summarize(folder):
    cfg = json.loads((folder/"config.json").read_text())
    rows = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    seeds = cfg["seeds"]
    scores = {(r["arm"],r["seed"]):r for r in rows}
    if len(scores) != len(rows) or set(scores) != {(arm,s) for arm in ARMS for s in seeds}:
        raise ValueError("Need one complete run per seed and model")
    print("Mean validation cross-entropy in nats and perplexity exp(mean NLL)")
    print("Equal target counts per language and seed. PPL ratios use matched languages.")
    for lang in LANGS:
        print(f"\n{lang.upper()}")
        for arm in ARMS:
            normal = [scores[arm,s][lang]["nll"] for s in seeds]
            base = [scores["shared",s][lang]["nll"] for s in seeds]
            paired = [100*math.expm1(n-b) for n,b in zip(normal,base)]
            print(f"  {arm:7} NLL {mean(normal):.4f}   PPL {math.exp(mean(normal)):.2f}   "
                  f"vs shared {100*math.expm1(mean(normal)-mean(base)):+.2f}%   "
                  f"per seed", *[f"{d:+.2f}%" for d in paired])
            if arm=="shared":
                continue
            swapped = [scores[arm,s][lang+"_swap"]["nll"] for s in seeds]
            ratios = [math.exp(w-n) for w,n in zip(swapped,normal)]
            print(f"    swapped/correct PPL {math.exp(mean(swapped)-mean(normal)):.3f}x   per seed",
                  *[f"{r:.3f}x" for r in ratios])
            for region in ("first","early","later"):
                d = mean(scores[arm,s][lang+"_swap"][region]-scores[arm,s][lang][region] for s in seeds)
                print(f"    {region:5} swapped minus correct NLL {d:+.4f}")
    print("\nMean across both languages")
    for arm in ARMS:
        nll = mean(scores[arm,s][l]["nll"] for s in seeds for l in LANGS)
        print(f"{arm:7} NLL {nll:.5f}   PPL {math.exp(nll):.2f}")


@torch.no_grad()
def examples(folder):
    import tiktoken
    torch.set_num_threads(2)
    cfg = json.loads((folder/"config.json").read_text())
    tokenizer = tiktoken.get_encoding("gpt2")
    model = BilingualGPT(**cfg["model"],arm="routed").eval()
    for s in cfg["seeds"]:
        model.load_state_dict(torch.load(folder/f"routed-{s}.pt",map_location="cpu",weights_only=True))
        print(f"\nSeed {s}, same text with EN and ES queries. Next token probabilities")
        for prompt in ("Albert Einstein","Pablo Picasso","Barcelona","Lionel Messi"):
            ids = torch.tensor([tokenizer.encode(prompt)]*2)
            probabilities = model(ids,torch.arange(2))[:,-1].softmax(-1)
            print(f"  {prompt}")
            for word in (" the"," de"):
                token, = tokenizer.encode(word)
                print(f"    {word!r}", *[f"{lang} {p:.4%}" for lang,p in zip(LANGS,probabilities[:,token])])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--examples",action="store_true")
    args=parser.parse_args()
    summarize(args.folder)
    if args.examples:
        examples(args.folder)
