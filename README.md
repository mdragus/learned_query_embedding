# Learned query embedding

Does the first attention query need the latest token's identity to predict the next token? And how much does the direct residual connection matter?

For token position t, let x be the token embedding plus the learned absolute position embedding. Let u be a single trainable vector shared across positions plus that same position embedding. The first attention sublayer uses the following inputs.

| Mode | Query input | Key and value input | Residual |
| --- | --- | --- | --- |
| baseline | x | x | x |
| query | u | x | x |
| residual | x | x | u |
| both | u | x | u |

LayerNorm precedes each projection. In `both`, the current token still contributes through its key and value. The causal mask includes the diagonal. A head can learn to recover the current token from attention. The first FFN and every subsequent block use standard pre-norm residual connections.

All modes train from scratch. For a given seed, the common weights, sequence of training windows, and validation windows match exactly. Each variant adds one vector of size d. We match training tokens and optimizer steps, without claiming identical FLOPs. The learned query projection is computed once per position and broadcast across the batch.

## Run

Use Python 3.10+ with PyTorch and NumPy. Supply a directory with train.bin, val.bin and meta.json. By default each binary is a stream of little-endian uint16 IDs and the JSON contains a vocab_size integer. Set dtype to uint8 in the metadata for byte data.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py data/english --out runs/english --steps 1200 --save
python summarize.py runs/english --attention data/english/val.bin
```

Choose an unused output directory. Each run writes config.json with input hashes and metrics.jsonl with validation loss in nats, perplexity, elapsed time including evaluation, and parameter counts. Use --save for final weights or omit --attention to summarize without them. Training samples windows with replacement. Validation uses all complete non-overlapping target windows in order. The summary reports arithmetic mean perplexity across seeds.

## Reproduce the byte-level pilot

Start with the 20M-token GPT-2 TinyStories data from the neuron utilization project, split into 19.6M training and 400k validation tokens. The conversion uses the first 100k training and 10k validation tokens, including GPT-2 document delimiters. For exact input verification compare the hashes with results/pilot/config.json.

```sh
python -m pip install tiktoken
python prepare_bytes.py ../increase_utilization_of_neurons/data/english data/bytes
python train.py data/bytes --device cpu --out runs/extended --steps 1200 --save
python summarize.py runs/extended --attention data/bytes/val.bin
```

The saved summary can also be read with `python summarize.py results/pilot`. The repository excludes the corpus and model weights.

## Pilot results

Mean held-out byte perplexity across three paired seeds. Lower is better. Each two-layer model used 4 heads, width 64, context 64, batch 16, and AdamW at 0.002. Each run saw 1,228,800 sampled bytes by step 1,200. Validation scored 42,432 targets.

| Mode | Step 300 | Step 600 | Step 1,200 |
| --- | ---: | ---: | ---: |
| baseline | 8.296 | 6.105 | 4.807 |
| query | 8.368 | 6.204 | **4.706** |
| residual | 11.116 | 8.213 | 5.613 |
| both | 14.934 | 8.423 | 5.267 |

The query-only change overtook the baseline late and finished 2.1% lower on average, winning all three paired comparisons. Replacing the direct token residual hurt in both configurations. In the combined model at least one first-layer head assigned 95% or more of its attention to the current byte at the last position, averaged over validation windows, in every seed. This is consistent with recovering a path to the latest byte, though attention weights alone cannot establish what the head writes.

These are exploratory results on a small subset with repeated sampling. The ordering changed during training. Check longer runs, more seeds, and subword data before generalizing. Byte perplexity and GPT-2 token perplexity have different units.

[Per-seed metrics and attention weights](results/pilot/summary.txt) · [Learning curves in JSONL](results/pilot/metrics.jsonl)

## Bilingual experiments

See [Parallel first-layer queries](PARALLEL.md) for the one-query, four-query and averaging comparisons on English and Spanish Wikipedia.
