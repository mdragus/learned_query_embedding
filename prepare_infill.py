"""Build GPT-2 infilling examples from CPython source without executing it."""
import argparse
import hashlib
import tarfile
from pathlib import Path
import numpy as np

ROOT = Path("data/python-infill")
SHA = "56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1"


def infill(ids):
    # 31 prefix, delimiter, 32 suffix, delimiter, 64 missing tokens.
    if len(ids) != 127:
        raise ValueError("Expected 127 tokens")
    return ids[:31] + [50257] + ids[95:] + [50258] + ids[31:95]


def prepare(path):
    import tiktoken
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected Python-3.12.3.tar.xz")
    enc = tiktoken.get_encoding("gpt2")
    pools = {"train": [], "val": []}
    seen = set()
    with tarfile.open(path, "r|xz") as tar:
        for f in tar:
            if not (f.isfile() and f.name.startswith("Python-3.12.3/Lib/") and f.name.endswith(".py")):
                continue
            split = "val" if hashlib.sha256(f.name.encode()).digest()[0] < 26 else "train"
            ids = enc.encode_ordinary(tar.extractfile(f).read().decode("utf8", "replace"))
            for i in range(0, len(ids)-126, 127):
                row = infill(ids[i:i+127])
                key = tuple(row[-64:])
                if key not in seen:
                    pools[split].append(row)
                    seen.add(key)
    ROOT.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(401)
    for split, count in (("train",4096), ("val",128)):
        indices = rng.choice(len(pools[split]), count, replace=False)
        np.save(ROOT/f"py-{split}.npy", np.array([pools[split][i] for i in indices], dtype="<u2"))
        print(split, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    prepare(parser.parse_args().archive)
