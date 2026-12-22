<h1 align="center">QAViC</h1>
<p align="center"><strong>Training-Free Query-Adaptive Visual Token Compression</strong></p>
<p align="center">
  <a href="#run-the-demo">Demo</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#benchmark-results">Results</a> &nbsp;·&nbsp;
  <a href="QACR-TF/README.md">Evaluation guide</a> &nbsp;·&nbsp;
  <a href="QACR-TF/results/README.md">All scores</a>
</p>

**Which image tokens should a model keep when the question changes?** QAViC ranks tokens during prefill using signals from the current prompt. It shortens the sequence for subsequent language layers without training a router or loading an extra checkpoint.

![The same workshop scene with image tokens selected for reading the number 27 and counting three pencils.](QACR-TF/assets/selection.png)

**Figure 1. Same image, different questions.** Qwen3.5-4B keeps 460 of 1,536 image tokens for each question. The two selections share 392 positions. Red and blue mark the 68 positions unique to each question. The [input scene](QACR-TF/assets/workshop.png) is AI-generated. The masks and answers come from [recorded inference](QACR-TF/results/demo.json). [PDF](QACR-TF/assets/selection.pdf)

## Run the demo

Use Python 3.12 and a CUDA GPU. The first run downloads the Qwen3.5-4B weights unless you provide a local checkpoint. The example image is included.

```bash
git clone --depth 1 https://github.com/pengrui-art/QAViC.git
cd QAViC/QACR-TF
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --output selection.json --scores scores.csv
```

The demo saves the selected positions for each question and a CSV of per-token scores. To try another image with a local checkpoint, run the following from the same directory.

```bash
python demo.py --model /path/to/Qwen3.5-4B --image photo.png \
  --question "What color is the car?" --keep 0.30
```

## How it works

![Attention proxy, query similarity and the measured selection boundary for the car-number question.](QACR-TF/assets/scoring.png)

**Figure 2. From prompt signals to a selection.** For the car-number question, each point in (c) corresponds to one image token in (a) and (b). The dashed line marks the lowest retained score. The red points are the 460 selected tokens. [Token scores](QACR-TF/results/scores.csv) · [PDF](QACR-TF/assets/scoring.pdf)

1. **Choose a layer.** On Qwen3.5-4B the depth policy selects full-attention layer 19 of 32 (zero-based). On 0.8B it selects layer 3 or 7 depending on the budget.
2. **Score each candidate.** Combine a normalized query–key attention proxy $a_i$ with the normalized cosine similarity $q_i$ to the mean of up to 64 trailing prompt states. On 4B a gate $g$ adjusts the similarity term for each question.
3. **Keep the top scores.** Rank candidates by $s_i = w_a a_i + w_q g q_i$. Keep the highest-scoring candidates and all protected positions, then resume inference in sequence order.

The [implementation](QACR-TF/qacr/external_sota_patch.py) retains the identifier `qacr_tf`. The [earlier QACR guide](README-QACR.md) covers learned routing.

## Benchmark results

At a **30% candidate keep target**, QAViC retained **98.22%** of the full model’s score on Qwen3.5-4B and **74.85%** on Qwen3.5-0.8B. The smaller model lost the most on DocVQA and TextVQA.

![Score retention across three budgets for four methods on two models, with per-task retention for QAViC at the 30% target.](QACR-TF/assets/retention.png)

**Figure 3. Retention across model sizes and tasks.** Panels (a) and (b) average seven benchmark ratios. Panel (c) shows each ratio separately at the lowest budget. A value above 100% indicates that the compressed run scored higher than its full-model reference on that task. [Full tables](QACR-TF/results/README.md) · [PDF](QACR-TF/assets/retention.pdf)

| Qwen3.5-4B | GQA | VQAv2 | TextVQA | ChartQA | DocVQA | POPE | MME | Retention |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 63.18 | 79.31 | 81.54 | 82.56 | 91.45 | 87.74 | 2286.17 | 100.00% |
| QAViC 30% | 62.35 | 76.96 | 79.24 | 78.96 | 89.85 | 87.50 | 2309.86 | 98.22% |
| QAViC 45% | 61.87 | 77.07 | 80.15 | 80.44 | 89.91 | 87.47 | 2300.72 | 98.49% |
| QAViC 68% | 61.90 | 78.01 | 81.54 | 81.48 | 91.01 | 87.54 | 2246.05 | 98.94% |

**Reading the numbers.** For each task, divide the compressed score by the full-model score. Retention is the mean of these seven ratios, expressed as a percentage. MME uses native points. The other columns use a 0–100 scale. Scores can fluctuate with sampling and batching.

**Scope.** These retrospective runs used a heuristic candidate window with a protected prefix and suffix. The demo uses the processor’s exact image mask for visualization. The target describes the fraction kept at the pruning layer. End-to-end latency, memory savings and FLOPs require separate measurements. Batch sizes and sampling settings varied across methods.

To check both tables from the repository root with Python alone, run `python QACR-TF/scripts/report.py`. See the [full tables](QACR-TF/results/README.md), [4B data](QACR-TF/results/4b.csv), [0.8B data](QACR-TF/results/08b.csv) and [evaluation protocol](QACR-TF/README.md#evaluation-protocol) for the underlying scores and settings.
