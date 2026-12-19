"""Pool equal-sized validation splits by averaging log losses before exponentiation."""
from pathlib import Path
import argparse
import json
import math
from statistics import mean


def summarize(folder):
    cfg = json.loads((folder/"config.json").read_text())
    rows = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    seeds, arms = cfg["seeds"], cfg["arms"]
    lookup = {(r["arm"],r["seed"],r["step"]):r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError("Duplicate measurements")
    mixed = cfg.get("infill",False)
    groups = [("English",["en"]),("Spanish",["es"])]
    if mixed:
        groups.append(("Python infill",["py"]))
    groups.append(("Balanced",[g[1][0] for g in groups]))
    print("Perplexity from mean validation log loss")
    print(f"Device {cfg['device']} | seeds {seeds} | steps {cfg['steps']} | batch {cfg['batch']}")
    for step in sorted({r["step"] for r in rows}):
        if not all((a,s,step) in lookup for s in seeds for a in arms):
            print(f"Step {step}: incomplete")
            continue
        print(f"\nStep {step} | {step*cfg['batch']*128 - (step*cfg['batch']//3*64 if mixed else 0):,} targets per model")
        for name,langs in groups:
            print(name)
            def scores(arm):
                return [mean(lookup[arm,s,step]["nll"][l] for l in langs) for s in seeds]
            base = scores("single")
            for arm in arms:
                vals = scores(arm)
                change = 100*math.expm1(mean(vals)-mean(base))
                deltas = [100*math.expm1(v-b) for v,b in zip(vals,base)]
                print(f"  {arm:7}  PPL {math.exp(mean(vals)):8.2f}   vs single {change:+7.2f}%   by seed",
                      *[f"{d:+.2f}%" for d in deltas])
    for arm in arms:
        measurements = [r for r in rows if r["step"]==cfg["steps"] and r["arm"]==arm]
        if len(measurements)==len(seeds):
            print(f"{arm}: {measurements[0]['params']:,} parameters, "
                  f"mean {mean(r['seconds'] for r in measurements):.2f}s including validation")
    if not all((a,s,cfg["steps"]) in lookup for a in arms for s in seeds):
        raise SystemExit("Incomplete run")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    summarize(p.parse_args().folder)
