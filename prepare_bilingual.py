"""Sample one fixed-length window per article, with held-out articles per language."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import tiktoken

from prepare_wiki import digest, shard

DEST = Path("data/bilingual-wiki")
REVISION = "110aa6c9704232867188a86f46a16df4dc6efd86"
ES_SHA = "09fcc5eb122edc35fb507935643995999e01cc286f1968d14a5a71f24d2a7cf8"


def spanish():
    path = Path("data/wiki-cache/train-00004-of-00013.parquet")
    if not path.exists():
        import requests
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.es/{path.name}"
        tmp = path.with_suffix(".download")
        with requests.get(url,stream=True,timeout=90) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(2**20):
                f.write(chunk)
        if digest(tmp) != ES_SHA:
            raise ValueError("Spanish shard digest mismatch")
        tmp.replace(path)
    if digest(path) != ES_SHA:
        raise ValueError("Corrupt Spanish shard")
    return path


def prepare():
    if DEST.exists():
        return
    enc = tiktoken.get_encoding("gpt2")
    seen = set()
    DEST.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=DEST.parent) as parent:
        root = Path(parent)/"tmp"
        root.mkdir()
        for lang, source in [("en",shard(9)),("es",spanish())]:
            table = pq.read_table(source,columns=["id","text"])
            rng = np.random.default_rng(316)
            perm = rng.permutation(len(table))
            windows, ids = [], []
            for start in range(0,len(table),128):
                chunk = table.take(perm[start:start+128])
                texts = chunk["text"].to_pylist()
                encoded = enc.encode_ordinary_batch(texts,num_threads=3)
                for key,text,tokens in zip(chunk["id"].to_pylist(),texts,encoded):
                    h = hashlib.sha256(text.encode()).digest()
                    if len(tokens)<129 or h in seen or (lang,key) in seen:
                        continue
                    seen.update([h,(lang,key)])
                    offset = int(rng.integers(len(tokens)-128))
                    windows.append(tokens[offset:offset+129])
                    ids.append((key,offset))
                    if len(windows)==4224:
                        break
                if len(windows)==4224:
                    break
            assert len(windows)==4224
            data = np.array(windows,dtype="<u2")
            np.save(root/f"{lang}-val.npy",data[:128])
            np.save(root/f"{lang}-train.npy",data[128:])
            (root/f"{lang}-articles.json").write_text(json.dumps(ids))
            print(lang, data.shape)
        root.rename(DEST)


if __name__ == "__main__":
    prepare()
