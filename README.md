# QAViC · Query-Adaptive Visual Token Compression

**Which image tokens should a model keep when the question changes?** QAViC uses the current prompt to rank tokens during prefill. It shortens the sequence for the remaining language layers without training a router or loading an extra checkpoint.

[Run the demo](#run-the-demo) · [Benchmark results](#benchmark-results) · [Evaluation guide](QACR-TF/README.md) · [All scores](QACR-TF/results/README.md) · [Earlier QACR work](README-QACR.md)

![Two questions about a bar chart. The model answers Mar and 34, keeping 128 shared tokens and 34 unique tokens per question.](QACR-TF/assets/selection.png)

Each grid shows the **162 of 540 image tokens** kept for one question. Navy marks shared positions, teal and orange mark positions unique to each question, and light gray marks dropped positions. The grids come from [two recorded model runs](QACR-TF/results/demo.json) on the [same chart](QACR-TF/assets/months.png). The grids record selection decisions. They do not measure each token’s influence on the answer.

## Run the demo

Use Python 3.12 and a CUDA GPU. The first run downloads the Qwen3.5-4B weights unless you provide a local checkpoint. The example image is included.

```bash
git clone --depth 1 https://github.com/pengrui-art/QACR.git
cd QACR/QACR-TF
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --output selection.json
```

The recorded answers were **Mar** for the highest month and **34** for May. To try your own chart, run the following from the same directory.

```bash
python demo.py --model /path/to/Qwen3.5-4B --image chart.png \
  --question "Which category has the largest value?" --keep 0.30
```

## How it works

1. **Choose a layer.** On Qwen3.5-4B, the depth policy picks full-attention layer 19 of 32 (zero-based). The 0.8B policy uses layer 3 or 7 depending on the budget.
2. **Rank candidates.** Combine a query–key attention proxy with cosine similarity to the mean of the final prompt states. The 4B configuration adjusts the contribution of similarity for each example.
3. **Shorten the sequence.** Keep the highest-ranked candidates and all protected positions, then continue inference in sequence order.

The [implementation](QACR-TF/qacr/external_sota_patch.py) and command line retain the research name `qacr_tf`. The original learned routing experiments remain available in the [QACR guide](README-QACR.md).

## Benchmark results

On **Qwen3.5-4B**, QAViC retained **98.22%** of the full model’s score at a **30% candidate keep target** across seven benchmarks. On **Qwen3.5-0.8B**, the same target retained **74.85%**. The smaller model benefited more from a higher budget.

![Score retention at 30%, 45% and 68% targets for QAViC, VisionZip, VisPruner and FastV on both model sizes.](QACR-TF/assets/retention.png)

| Qwen3.5-4B | GQA | VQAv2 | TextVQA | ChartQA | DocVQA | POPE | MME | Retention |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 63.18 | 79.31 | 81.54 | 82.56 | 91.45 | 87.74 | 2286.17 | 100.00% |
| QAViC 30% | 62.35 | 76.96 | 79.24 | 78.96 | 89.85 | 87.50 | 2309.86 | 98.22% |
| QAViC 45% | 61.87 | 77.07 | 80.15 | 80.44 | 89.91 | 87.47 | 2300.72 | 98.49% |
| QAViC 68% | 61.90 | 78.01 | 81.54 | 81.48 | 91.01 | 87.54 | 2246.05 | 98.94% |

**Reading the numbers.** For each task, divide the compressed score by the full-model score. Retention is the mean of these seven ratios, expressed as a percentage. MME uses native points. The other columns use a 0–100 scale. Scores can fluctuate with sampling and batching.

**Scope.** These retrospective runs used a heuristic candidate window with a protected prefix and suffix. The demo uses the processor’s exact image mask for visualization. The target describes the fraction kept at the pruning layer. End-to-end latency, memory savings and FLOPs require separate measurements. Batch sizes and sampling settings varied across methods.

To check both tables from the repository root with Python alone, run `python QACR-TF/scripts/report.py`. See the [full tables](QACR-TF/results/README.md), [4B data](QACR-TF/results/4b.csv), [0.8B data](QACR-TF/results/08b.csv) and [evaluation protocol](QACR-TF/README.md#evaluation-protocol) for the underlying scores and settings.
