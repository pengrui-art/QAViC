# QACR-TF · Training-free evaluation for QAViC

Run the commands below from `QACR-TF/`. The [project homepage](../README.md) covers installation and the two-question demo. This directory contains a separate `qacr` package for training-free evaluation. The root package implements the earlier learned routers.

## Check the results offline

```bash
python scripts/report.py
```

This standard-library script checks the metric, sample count and completeness of all 182 aggregate records. It then rebuilds the [tables](results/README.md) from [4B](results/4b.csv) and [0.8B](results/08b.csv) scores. Per-example predictions, source datasets and model weights are excluded. Recomputing individual task scores requires running inference.

For each model and task, divide the compressed score by the corresponding full-model score. Average the seven ratios with equal weight, then multiply by 100. Use the unrounded CSV values. This gives MME the same weight as each other benchmark even though its raw scores are much larger.

## Run a small evaluation

Provide a Qwen3.5 checkpoint and a local copy of the ChartQA dataset. For example, from the environment described in the [installation instructions](../README.md#run-the-demo), download the evaluation split or point the command at an existing mirror.

```bash
hf download lmms-lab/ChartQA --repo-type dataset --local-dir ../data/ChartQA \
  --include "README.md" "data/test-*.parquet"

python scripts/eval_external_sota.py \
  --model Qwen/Qwen3.5-4B --local-data-dir ../data \
  --dataset chartqa --max-samples 2 --batch-size 1 --num-workers 0 \
  --method qacr_tf --qacr-tf-keep-ratio 0.30 \
  --out-dir runs/chartqa --dump-selection-dir runs/chartqa/traces \
  --dump-selection-limit 2
```

Look in `runs/chartqa/qacr_tf_chartqa_results.json` for the metrics, resolved generation settings, pruning layer and predictions. The two examples check the pipeline. Omit `--max-samples` for the complete split and use a new output directory for each configuration. Use `--model Qwen/Qwen3.5-0.8B` for the smaller model.

To inspect the first saved trace, run the following in Bash.

```bash
traces=(runs/chartqa/traces/*_0000.json)
python scripts/visualize_qacr_tf_selection.py --trace-json-a "${traces[0]}" \
  --output runs/chartqa/selection.png
```

The [loader](qacr/data/vqa_dataset.py) expects the following subdirectories beneath `--local-data-dir`. They mirror the respective `lmms-lab` datasets. Preserve their original file layout.

| CLI dataset | Directory | Evaluation split | Examples | Metric |
|:---|:---|:---|---:|:---|
| `gqa` | `GQA/` | validation, paired `val_balanced_instructions` and `val_balanced_images` | 132,062 | Accuracy |
| `vqav2` | `VQAv2/` | validation | 194,354 | VQA accuracy |
| `textvqa` | `textvqa/` | validation | 5,000 | VQA accuracy |
| `chartqa` | `ChartQA/` | test | 2,500 | Relaxed accuracy |
| `docvqa` | `DocVQA/` | validation, DocVQA configuration | 5,349 | ANLS |
| `pope` | `POPE/` | test | 9,000 | Accuracy |
| `mme` | `MME/` | test | 2,374 | MME score |

## Evaluation protocol

The tables summarize saved April–May 2026 runs. The evaluator uses benchmark-specific prompts and scoring, sampling with seed 42 and thinking disabled. These are local implementations of the methods on Qwen3.5. Batch size, shard count, sampling order and the stage where compression happens vary by method. The CSV files record these settings per task. The field `mean_compute` is a method-specific ratio reported by the evaluator. It cannot establish hardware speedup.

| Method | Replacement flags for the 30% target |
|:---|:---|
| Full model | `--method original` |
| QAViC | `--method qacr_tf --qacr-tf-keep-ratio 0.30` |
| FastV | `--method fastv --k-layer 3 --keep-ratio 0.30` |
| VisionZip | `--method visionzip --dominant-ratio 0.25 --contextual-ratio 0.05` |
| VisPruner | `--method vispruner --vispruner-target-compute 0.30` |

For the 45% and 68% targets, change the keep or target ratio. For VisionZip, change only the dominant ratio to 0.40 or 0.63. A CSV value of 1 in `order_independent_sampling` corresponds to `--order-independent-sampling`. For sharded runs use `--num-shards N --shard-id I` with each index from 0 to N−1 and distinct output files. Merge the outputs of a single configuration with [merge_eval_shards.py](scripts/merge_eval_shards.py).

### How QAViC selects tokens

- The [evaluation driver](scripts/eval_external_sota.py) chooses a full-attention layer. For 4B this is layer 19, near 61% of model depth. For 0.8B the 30% and 45% targets use layer 3 and the 68% target uses layer 7. Indices start at zero.
- The [pruning code](qacr/external_sota_patch.py) combines normalized query–key scores and cosine similarity to the mean of up to 64 trailing hidden states. The document and general QA profiles use different weights. The 4B recipe gates the similarity term per example. Both recipes omit token energy and delete low-scoring candidates.
- The historical candidate window protects up to 16 prefix and 96 suffix positions, each capped at one quarter of the sequence. Candidates can include text or padding and exclude some image tokens. The target applies only to this window. For a single image at batch size 1, `--qacr-tf-use-true-visual-mask` requests the processor’s image mask. The [demo](demo.py) verifies this mask and uses greedy decoding.

### Follow-up checks on 4B

On May 9, the following evaluations used batch size 1, four shards and order-independent sampling. They retained the original candidate window. Changes in both batching and sampling prevent attributing the differences to either factor alone. The main tables keep the original runs.

| Task | Target | Original run | Follow-up |
|:---|---:|---:|---:|
| ChartQA | 30% | 78.96 | 79.92 |
| MME | 30% | 2309.86 | 2272.58 |
| MME | 45% | 2300.72 | 2274.43 |
| MME | 68% | 2246.05 | 2278.43 |

## Rebuild the figures

From this directory, run the following with NumPy and Matplotlib installed. The scripts use the recorded files and run on CPU.

```bash
python scripts/figures.py --pdf-dir assets
```

The [workshop scene](assets/workshop.png) was generated with OpenAI image generation for this demonstration. The model ran twice on this image using greedy decoding, the exact image mask and the same short-answer prompt template as the original chart demo. The illustration is separate from the seven benchmark datasets.

- **Selection.** The [trace](results/demo.json) records zero-based indices in the 32 × 48 image grid. Shared positions appear dark gray, dropped positions light gray, and positions exclusive to a question red or blue.
- **Scoring.** The [CSV](results/scores.csv) contains normalized signals, weights, gate values and the combined score. Question indices follow the JSON order. The plotting script recomputes each score and checks the top 460 indices for both questions before rendering. The masks show selection decisions and do not measure causal influence on the answer.
- **Retention.** The [report script](scripts/report.py) reads both benchmark CSVs. The heatmap uses the same unrounded per-task ratios as the curves.

To collect new outputs without overwriting the published data, use the following commands. GPU kernels and library versions can affect the exact ranking.

```bash
python demo.py --output selection.json --scores scores.csv
```

The [original chart](assets/months.png) and its [recorded outputs](results/months.json) are also available. To repeat that example, run the following.

```bash
python demo.py --image assets/months.png \
  --question "Which month has the highest value?" \
  --question "What is the value for May?"
```
