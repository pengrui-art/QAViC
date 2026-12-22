#!/usr/bin/env python3
"""Merge sharded eval_external_sota outputs into one canonical results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qacr.eval_utils import summarize_dataset_metrics


def _load_payload(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def _normalize_result_key(item: dict[str, Any]) -> str:
    sample_id = item.get("sample_id")
    if sample_id is None:
        raise ValueError("Encountered result item without sample_id.")
    parts = [
        str(sample_id),
        str(item.get("question", "")),
        str(item.get("question_type", "")),
        json.dumps(item.get("gt", ""), sort_keys=True, ensure_ascii=False),
    ]
    return " || ".join(parts)


def _aggregate_runtime_metrics(metrics_list: list[dict[str, Any]]) -> dict[str, float]:
    total_keys = [
        "runtime_generate_seconds_total",
        "runtime_prefill_seconds_total",
        "runtime_decode_seconds_total",
        "runtime_forward_seconds_total",
        "runtime_generate_calls_total",
        "runtime_prefill_calls_total",
        "runtime_decode_calls_total",
        "runtime_samples_profiled_total",
    ]
    totals: dict[str, float] = {}
    for key in total_keys:
        values = [float(metrics.get(key, 0.0) or 0.0) for metrics in metrics_list if metrics.get(key) is not None]
        if values:
            totals[key] = sum(values)

    if not totals:
        return {}

    profiled_samples = totals.get("runtime_samples_profiled_total", 0.0)
    generate_calls = totals.get("runtime_generate_calls_total", 0.0)
    prefill_calls = totals.get("runtime_prefill_calls_total", 0.0)
    generate_seconds = totals.get("runtime_generate_seconds_total", 0.0)
    prefill_seconds = totals.get("runtime_prefill_seconds_total", 0.0)

    derived: dict[str, float] = dict(totals)
    derived["runtime_peak_gpu_memory_allocated_mb"] = max(
        float(metrics.get("runtime_peak_gpu_memory_allocated_mb", 0.0) or 0.0) for metrics in metrics_list
    )
    derived["runtime_peak_gpu_memory_reserved_mb"] = max(
        float(metrics.get("runtime_peak_gpu_memory_reserved_mb", 0.0) or 0.0) for metrics in metrics_list
    )
    if generate_calls > 0:
        derived["runtime_e2e_seconds_per_batch"] = generate_seconds / generate_calls
    if prefill_calls > 0:
        derived["runtime_prefill_seconds_per_batch"] = prefill_seconds / prefill_calls
    if profiled_samples > 0:
        derived["runtime_e2e_seconds_per_sample"] = generate_seconds / profiled_samples
        derived["runtime_prefill_seconds_per_sample"] = prefill_seconds / profiled_samples
        derived["runtime_samples_per_second"] = profiled_samples / generate_seconds if generate_seconds > 0 else 0.0
    return derived


def _aggregate_safe_group_metrics(metrics_list: list[dict[str, Any]], total_samples: int) -> dict[str, float]:
    groups_total = sum(int(metrics.get("safe_generate_groups_total", 0) or 0) for metrics in metrics_list)
    if groups_total <= 0:
        return {}

    return {
        "safe_generate_groups_total": groups_total,
        "safe_singleton_groups_total": sum(
            int(metrics.get("safe_singleton_groups_total", 0) or 0) for metrics in metrics_list
        ),
        "safe_multi_sample_groups_total": sum(
            int(metrics.get("safe_multi_sample_groups_total", 0) or 0) for metrics in metrics_list
        ),
        "safe_grouped_samples_total": sum(
            int(metrics.get("safe_grouped_samples_total", 0) or 0) for metrics in metrics_list
        ),
        "safe_singleton_samples_total": sum(
            int(metrics.get("safe_singleton_samples_total", 0) or 0) for metrics in metrics_list
        ),
        "safe_mean_group_size": (float(total_samples) / float(groups_total)) if groups_total > 0 else 0.0,
        "safe_max_group_size": max(int(metrics.get("safe_max_group_size", 0) or 0) for metrics in metrics_list),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Shard JSON files to merge.")
    parser.add_argument("--out-file", required=True, help="Merged canonical *_results.json path.")
    args = parser.parse_args()

    input_paths = [Path(path) for path in args.inputs]
    payloads = [_load_payload(path) for path in input_paths]
    if not payloads:
        raise ValueError("No shard payloads loaded.")

    first_args = dict(payloads[0].get("args", {}))
    dataset = str(first_args.get("dataset", ""))
    method = str(first_args.get("method", ""))
    if not dataset or not method:
        raise ValueError("Shard payload is missing dataset/method metadata.")

    merged_results: list[dict[str, Any]] = []
    for path, payload in zip(input_paths, payloads):
        shard_args = payload.get("args", {})
        if str(shard_args.get("dataset", "")) != dataset or str(shard_args.get("method", "")) != method:
            raise ValueError(f"Incompatible shard metadata in {path}.")
        for item in payload.get("results", []):
            merged_results.append(item)

    merged_results.sort(key=lambda item: _normalize_result_key(item))
    total_samples = len(merged_results)
    if total_samples == 0:
        raise ValueError("No results found across input shards.")

    metrics_list = [payload.get("metrics", {}) for payload in payloads]
    total_evaluated_from_metrics = sum(int(metrics.get("total_evaluated", 0) or 0) for metrics in metrics_list)
    if total_evaluated_from_metrics > 0:
        mean_compute = sum(
            float(metrics.get("mean_compute", 0.0) or 0.0) * int(metrics.get("total_evaluated", 0) or 0)
            for metrics in metrics_list
        ) / total_evaluated_from_metrics
    else:
        mean_compute = 1.0

    metrics = {
        "accuracy": sum(float(item.get("acc", 0.0)) for item in merged_results) / total_samples,
        "raw_accuracy": sum(float(item.get("raw_acc", 0.0)) for item in merged_results) / total_samples,
        "mean_compute": mean_compute,
        "total_evaluated": total_samples,
    }
    metrics.update(_aggregate_safe_group_metrics(metrics_list, total_samples))
    metrics.update(_aggregate_runtime_metrics(metrics_list))
    metrics.update(summarize_dataset_metrics(merged_results, dataset))

    merged_args = dict(first_args)
    merged_args["num_shards"] = 1
    merged_args["shard_id"] = 0
    merged_args["out_file"] = str(Path(args.out_file))

    payload = {
        "metrics": metrics,
        "args": merged_args,
        "resolved_generation": payloads[0].get("resolved_generation", {}),
        "benchmark_protocol": payloads[0].get("benchmark_protocol", {}),
        "results": merged_results,
        "merge_metadata": {
            "merged_from_shards": len(input_paths),
            "input_files": [str(path) for path in input_paths],
        },
    }
    if "resolved_qacr_tf" in payloads[0]:
        payload["resolved_qacr_tf"] = payloads[0]["resolved_qacr_tf"]

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)

    print(f"Merged {len(input_paths)} shard files into {out_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
