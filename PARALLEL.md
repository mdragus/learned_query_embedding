# Parallel first-layer queries

Run from this directory with Python 3.10+, NumPy and PyTorch. The scripts
expect the four NumPy arrays in data/bilingual-wiki from prepare_bilingual.py.
For a fresh checkout, build and verify the data before training.
The public source shards require no account credentials.

```sh
python -m pip install -r requirements.txt pyarrow tiktoken requests
python prepare_bilingual.py
sha256sum -c bilingual.sha256
```


## Reproduce the CPU pilot

```sh
python -m unittest -q test_parallel
python parallel_queries.py --device cpu --out runs/local-test --arms single four mean
python summarize_parallel.py runs/local-test
```

## Run on an NVIDIA pod

Use a PyTorch CUDA image. Clone this repository in a writable directory and run
`bash run_parallel_cuda.sh`. The script checks for CUDA and runs the tests.
It uses all 4,096 training windows per language once per model (2,048 steps)
and includes a 384-step evaluation to compare with the CPU pilot. Output is
in runs/parallel-cuda. Pass another directory name for a fresh run.
Use tmux if disconnecting. Copy results to persistent storage before stopping
the pod. The script does not manage or stop the pod.

## What changes

The single arm is exactly the original learned-query GPT. The four arm
uses four independently trainable, position-conditioned query embeddings
and a shared first-layer query projection. All four evaluate the same keys
and values in a single batched causal attention call. Each query produces
four heads. Concatenate their four 128-dimensional outputs and project
512 to 128 once, then use the original residual, FFN and later blocks.
The wider projection's initial standard deviation is 0.01 to account for
the fourfold input width. The mean control averages the four outputs
before the original projection, adding only three learned vectors.
No router or language label enters the model.

Both languages have two examples per batch. Each seed uses the same weights
for all common parameters, the same first prompt, the same paired schedule
and 128 held-out windows per language across arms. Each training or validation
window contributes 128 targets. Validation is reported as exp(mean log loss)
over equally sized groups. Compare within each language. Three seeds and a
small corpus support exploratory comparisons only. Times include evaluation.

Data are GPT-2-tokenized excerpts from Wikimedia Wikipedia 20231101.en (shard 9)
and 20231101.es (shard 4), via https://huggingface.co/datasets/wikimedia/wikipedia
(CC BY-SA 3.0 and GFDL per dataset card). Article IDs and token offsets are
in data/bilingual-wiki/*-articles.json in validation then training order.

To check for collapse after training, run
`python probe_parallel.py runs/local-test`. This reports the frequency with which
two queries in the same head choose different maximum-attention positions at
the last token. It averages the six pairs across examples, heads and seeds.
A high rate demonstrates diversity, but does not establish language specialization.

### Adding Python infilling

With the same dependencies as above, run on Linux with CUDA from a fresh checkout.

```bash
curl -fLO https://www.python.org/ftp/python/3.12.3/Python-3.12.3.tar.xz
bash run_infill.sh Python-3.12.3.tar.xz
```

Each update uses the same two windows per language as the bilingual run plus two CPython Lib windows. Files are split before sampling and duplicate target spans removed. Predict the missing 64 tokens from 31 prefix and 32 suffix tokens with two delimiters. Only the missing tokens contribute to Python loss. Each task gets one third of the loss. This increases compute versus bilingual training. Compare arms within the mixed run. Python perplexity measures infilling, not functional correctness.

In runs/infill/ablation.jsonl positive delta_nll means replacing one query output with the other three outputs' mean hurt that task. Compare tasks within each seed since query indices are interchangeable across seeds. All queries run on every example.
