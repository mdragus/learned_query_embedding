"""Decode a prefix of each existing GPT-2 uint16 split into UTF-8 bytes."""
import argparse
import json
from pathlib import Path

import numpy as np
import tiktoken


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--train", type=int, default=100_000)
    p.add_argument("--val", type=int, default=10_000)
    args = p.parse_args()
    meta = json.loads((args.source / "meta.json").read_text())
    if meta["tokenizer"] != "gpt2":
        p.error("Expected GPT-2 tokens")
    enc = tiktoken.get_encoding("gpt2")
    args.dest.mkdir(parents=True, exist_ok=False)
    for split in ("train", "val"):
        ids = np.fromfile(args.source / f"{split}.bin", dtype="<u2", count=getattr(args, split))
        data = enc.decode_bytes(ids.tolist())
        (args.dest / f"{split}.bin").write_bytes(data)
        print(split, len(data), "bytes")
    (args.dest / "meta.json").write_text(json.dumps({"vocab_size": 256, "dtype": "uint8"}))


if __name__ == "__main__":
    main()
