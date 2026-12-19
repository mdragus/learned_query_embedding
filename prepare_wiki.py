"""Build a reproducible GPT-2 subset of English Wikipedia for the 124M run."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

REVISION = "ad5752b5e625abfcdeefe5ae0ad2c3721c4b2619"
SHARDS = {
    9: "465bd99719b0f2d1974402b7922a7a66399675dc6218a0a40057e0512592c07b",
    31: "55e58e33710b9326e1ce3aab1319377afd9ce18df089b08aba2ab9286228666e",
}
DEST = Path("data/wiki-en-98m")
TARGETS = 98_304_000
VALID = 400_000


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
        return h.hexdigest()


def shard(i):
    path = Path("data/wiki-cache") / f"train-{i:05d}-of-00041.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and digest(path) == SHARDS[i]:
        return path
    import requests
    url = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
           f"{REVISION}/20231101.en/{path.name}")
    tmp = path.with_suffix(".download")
    print("Downloading", path.name, flush=True)
    with requests.get(url, stream=True, timeout=90) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(2**20):
                f.write(chunk)
    if digest(tmp) != SHARDS[i]:
        raise ValueError(f"SHA-256 mismatch for shard {i}")
    tmp.replace(path)
    return path


def articles(i):
    import pyarrow.parquet as pq
    table = pq.read_table(shard(i), columns=["id", "text"])
    ids, texts = table["id"], table["text"]
    for pos in np.random.default_rng(2023+i).permutation(len(table)):
        yield ids[int(pos)].as_py(), texts[int(pos)].as_py()


def prepare():
    if DEST.exists():
        meta = json.loads((DEST / "meta.json").read_text())
        if meta["revision"] != REVISION or meta["train_tokens"] != TARGETS + 1 or meta["val_tokens"] != VALID:
            raise ValueError("Unexpected Wikipedia corpus configuration")
        for split in ("train", "val"):
            if digest(DEST / f"{split}.bin") != meta["sha256"][split]:
                raise ValueError(f"Corrupt {split} file")
        return meta
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    DEST.parent.mkdir(exist_ok=True)
    seen_ids, seen_texts = set(), set()
    counts = dict(train=0, val=0)
    docs = dict(train=0, val=0)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        root = Path(tmp) / "corpus"
        root.mkdir()
        with (root/"train.bin").open("wb") as train, (root/"val.bin").open("wb") as val:
            files = dict(train=train, val=val)
            for part, i in enumerate(SHARDS, 1):
                caps = dict(train=(TARGETS+1)*part//len(SHARDS), val=VALID*part//len(SHARDS))
                print(f"Encoding English Wikipedia shard {i}", flush=True)
                pending = []
                for key, text in articles(i):
                    if not text.strip() or key in seen_ids:
                        continue
                    h = hashlib.sha256(text.encode()).digest()
                    if h in seen_texts:
                        continue
                    seen_ids.add(key)
                    seen_texts.add(h)
                    split = "val" if int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big") % 100 == 0 else "train"
                    if counts[split] >= caps[split]:
                        continue
                    pending.append((split,text))
                    if len(pending) < 256:
                        continue
                    arrays = enc.encode_ordinary_batch([t for _,t in pending], num_threads=4)
                    for (s,_), tokens in zip(pending, arrays):
                        room = caps[s] - counts[s]
                        if room <= 0:
                            continue
                        tokens.append(enc.eot_token)
                        ids = np.asarray(tokens[:room],dtype="<u2")
                        files[s].write(ids.tobytes())
                        counts[s] += len(ids)
                        docs[s] += 1
                    pending.clear()
                    if counts == caps:
                        break
                if counts != caps:
                    raise ValueError(f"Shard {i} insufficient: {counts} vs {caps}")
                print(counts, flush=True)
        meta = dict(corpus="wikimedia/wikipedia", subset="20231101.en", revision=REVISION,
                    shards=list(SHARDS), tokenizer="gpt2", vocab_size=50304, dtype="<u2",
                    train_tokens=counts["train"], val_tokens=counts["val"], articles=docs,
                    sha256={s:digest(root/f"{s}.bin") for s in counts})
        (root/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
        root.rename(DEST)
    return meta


if __name__ == "__main__":
    print(prepare())
