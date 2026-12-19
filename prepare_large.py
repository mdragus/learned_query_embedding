"""Deterministic article/file splits for the large three-task experiment."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from prepare_bilingual import spanish
from prepare_infill import SHA, infill
from prepare_wiki import digest, shard

ROOT = Path("data/large-infill")
CACHE = Path("data/python-sources")
TASKS = ("en", "es", "py")
TRAIN, VAL = 327680, 1024
# Read Python text only. Never install, unpack onto disk or execute corpus code.
PROJECTS = """numpy/2.2.3 scipy/1.15.2 pandas/2.2.3 sympy/1.13.3
matplotlib/3.10.1 scikit-learn/1.6.1 Django/5.1.7 transformers/4.49.0
networkx/3.4.2 astropy/7.0.1 statsmodels/0.14.4 sqlalchemy/2.0.38
sphinx/8.2.3 dask/2025.2.0 IPython/8.32.0 pytest/8.3.5
pillow/11.1.0 jax/0.5.1 xarray/2025.1.2 bokeh/3.6.3""".split()


def fetch(project):
    import requests
    meta = requests.get(f"https://pypi.org/pypi/{project}/json", timeout=45)
    meta.raise_for_status()
    item, = [x for x in meta.json()["urls"] if x["packagetype"] == "sdist"]
    url, sha = item["url"], item["digests"]["sha256"]
    if not url.startswith("https://files.pythonhosted.org/") or not url.endswith(".tar.gz"):
        raise ValueError(project)
    path = CACHE / (project.replace("/", "-") + ".tar.gz")
    if not path.exists() or digest(path) != sha:
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as response, tmp.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_content(1 << 20):
                out.write(chunk)
        if digest(tmp) != sha:
            raise ValueError(project)
        tmp.replace(path)
    print("Verified", project, flush=True)
    return path, sha


def wiki(path):
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["text"])
    for i in np.random.default_rng(316).permutation(len(table)):
        yield table["text"][int(i)].as_py()


def sources(archives):
    for path in archives:
        with tarfile.open(path, "r|*") as stream:
            for member in stream:
                if not member.isfile() or not member.name.endswith(".py") or member.size > 2**21:
                    continue
                if path.suffix == ".xz" and not member.name.startswith("Python-3.12.3/Lib/"):
                    continue
                yield stream.extractfile(member).read().decode("utf8", "replace")


def windows(ids, code):
    n = 127 if code else 129
    for i in range(0, len(ids)-n+1, n):
        span = ids[i:i+n]
        yield infill(span) if code else span


def build(task, docs, dest, counts=(TRAIN, VAL)):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    code = task == "py"
    pools = [np.empty((n,129), dtype="<u2") for n in counts]
    # Reservoir sampling across all documents avoids bias toward early packages.
    sizes = [0, 0]
    seen = set()
    rng = np.random.default_rng(402)
    pending = []

    def process():
        encoded = enc.encode_ordinary_batch([text for _, text in pending], num_threads=6)
        for (s, _), tokens in zip(pending, encoded):
            for row in windows(tokens, code):
                key = hashlib.sha256(np.asarray(row[-64:] if code else row[1:],dtype="<u2").tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
                i = sizes[s]
                sizes[s] += 1
                j = i if i < counts[s] else int(rng.integers(i+1))
                if j < counts[s]:
                    pools[s][j] = row
        pending.clear()

    for text in docs:
        split = int(hashlib.sha256(text.encode()).digest()[0] < 6)
        pending.append((split, text))
        if len(pending) == 256:
            process()
    if pending:
        process()
    print(task, "available train/val", sizes, flush=True)
    if any(a < b for a,b in zip(sizes,counts)):
        raise ValueError(f"Insufficient {task} windows: {sizes}")
    for split, pool in zip(("train","val"), pools):
        np.save(dest/f"{task}-{split}.npy", pool)


def prepare(cpython):
    if digest(cpython) != SHA:
        raise ValueError("Expected Python-3.12.3.tar.xz")
    CACHE.mkdir(parents=True,exist_ok=True)
    if ROOT.exists():
        verify(ROOT)
        return
    with TemporaryDirectory(dir=ROOT.parent) as tmp, ThreadPoolExecutor(4) as ex:
        dest = Path(tmp)/"ready"
        dest.mkdir()
        jobs = [ex.submit(fetch,p) for p in PROJECTS]
        en, es = shard(9), spanish()
        build("en", wiki(en), dest)
        build("es", wiki(es), dest)
        archives = dict([ (cpython, SHA) ] + [j.result() for j in jobs])
        build("py", sources(archives), dest)
        meta = dict(sources={p.name:sha for p,sha in archives.items()},
                    wiki={p.name:digest(p) for p in (en,es)},
                    arrays={p.name:digest(p) for p in sorted(dest.glob("*.npy"))})
        (dest/"manifest.json").write_text(json.dumps(meta,indent=2))
        dest.rename(ROOT)


def verify(root):
    meta = json.loads((root/"manifest.json").read_text())
    for task in TASKS:
        for split, count in (("train",TRAIN),("val",VAL)):
            path = root/f"{task}-{split}.npy"
            if digest(path) != meta["arrays"][path.name] or np.load(path,mmap_mode="r").shape != (count,129):
                raise ValueError(f"Invalid data: {path}")


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]))
