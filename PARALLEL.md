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

### 354M to 357M three-task comparison

Use the dependencies above on Linux with a BF16-capable CUDA GPU. Prepare the larger corpus using the same CPython archive as above. The script also fetches source distributions from PyPI, reads Python files as text, and records archive and array digests in the data manifest. It never runs corpus code. Each document is assigned to one split by its content hash. We discard repeated target token sequences and sample 327,680 training and 1,024 held-out windows per task. This is a new split, so compare arms within this run.

```bash
python -m unittest -q test_large test_parallel test_infill
python -u prepare_large.py Python-3.12.3.tar.xz
python -u train_large.py --volume /workspace/parallel-experiments/large-infill
```

The default local run directory is `runs/large-infill`. Omit the optional volume argument for local storage only. Allow about 25 GB locally and 14 GB on the volume. Repeat the training command from the same checkout to resume a local interruption. The local checkpoint includes AdamW state and the last completed 2,048-step interval. Completed models and their metrics are copied to the volume. An interrupted pod with a lost local disk cannot resume from an optimizer checkpoint on the volume.

For each of three seeds, train one model at a time in order of single query, four averaged queries, and four concatenated queries. Each uses 24 layers, 16 heads, width 1,024 and context length 128. All arms for a seed use the same shuffled example schedule. Each of 20,480 updates has 16 sequences per task, or 6,144 input tokens and 5,120 supervised targets. AdamW warms up for 800 steps to 0.0002 and decays to 0.00002 with a cosine schedule. Gradient norm is clipped to 1. Training and evaluation use BF16 autocast with FP32 parameters. Validation runs at step 256 and every 2,048 steps. After all nine runs, inspect summary.txt and ablation.jsonl as above. This is a fixed-budget comparison with 104,857,600 targets per model.

### Top-1 query selection

With the large run and its dataset still present, start the selector separately.

```bash
python -m unittest -q test_selector test_large
python -u train_selector.py --volume /workspace/parallel-experiments/large-selector
```

The selector trains three new seeds sequentially in `runs/large-selector`. It reads the nine original results, verifies dataset and schedule compatibility, and produces a combined comparison. The checkpoint naming and local resume procedure follow the large run above. Use commit 85c1a89 to resume an unfinished original run created with that commit.

At each position a linear router sees the current token embedding and the running mean of the embeddings through that position, normalized separately. It chooses one of the same four learned prompts used by the averaging variant. The selected prompt plus position goes through the shared query projection. All heads use that selection and only one first-layer attention is evaluated per token. No task label is provided. The gradients use a straight-through softmax estimator. Training adds 0.01 times four times the dot product of batch assignment fractions and mean routing probabilities. Evaluation uses task losses alone.

Route shares in the per-seed JSONL files are recorded separately for inputs 0–63 and 64–127. Compare the latter across tasks, since these inputs predict the Python hole. Indices may permute between seeds. Routing differences alone need not indicate useful specialization. The router has 8,192 weights and access to content, so a gain could reflect this extra input as well as selection.
