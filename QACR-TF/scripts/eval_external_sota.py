#!/usr/bin/env python3
"""External Training-Free SOTA Evaluation Script for Qwen3.5-VL on VQA datasets."""

import argparse
import hashlib
import inspect
import json
import logging
import os
import random
import re
import sys
import time
import types
from pathlib import Path
from tqdm import tqdm

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qacr.data.vqa_dataset import VQADataset
from qacr.eval_utils import (
    compute_vqa_accuracy,
    get_official_generation_config,
    postprocess_generation,
    summarize_dataset_metrics,
)
from transformers import AutoModelForImageTextToText, AutoProcessor
from scripts.prompts import eval_collate_fn
from qacr.external_sota_patch import (
    apply_fastv,
    apply_lvpruning,
    apply_qacr_tf,
    apply_shortv,
    apply_sparsevlm,
    apply_vispruner,
    apply_visionzip,
    apply_crop,
    apply_spider,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.environ.get("MODEL") or str((REPO_ROOT.parent / "Model" / "Qwen35-08B").resolve())
DEFAULT_LOCAL_DATA_DIR = os.environ.get("LOCAL_DATA_DIR") or os.environ.get("DATA_DIR") or str((REPO_ROOT.parent / "data").resolve())


def _format_metric_value(value):
    if isinstance(value, (int, float)):
        return f"{value:.4f}"
    return str(value)


def _set_reproducibility(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            logger.warning("Failed to fully enable deterministic algorithms: %s", exc)


def _derive_order_independent_seed(base_seed: int, sample_ids: list[str]) -> int:
    digest = hashlib.sha256()
    digest.update(str(int(base_seed)).encode("utf-8"))
    for sample_id in sample_ids:
        digest.update(b"\0")
        digest.update(str(sample_id).encode("utf-8"))
    # Keep the derived seed valid for numpy, torch, and python random.
    return int.from_bytes(digest.digest()[:8], byteorder="big", signed=False) % (2**32)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _runtime_stage_from_inputs(args, kwargs) -> str:
    input_ids = kwargs.get("input_ids")
    if input_ids is None and len(args) > 0 and isinstance(args[0], torch.Tensor):
        input_ids = args[0]
    inputs_embeds = kwargs.get("inputs_embeds")
    past_key_values = kwargs.get("past_key_values")

    seq_len = None
    if isinstance(input_ids, torch.Tensor):
        seq_len = int(input_ids.shape[1]) if input_ids.ndim >= 2 else int(input_ids.shape[0])
    elif isinstance(inputs_embeds, torch.Tensor):
        seq_len = int(inputs_embeds.shape[1]) if inputs_embeds.ndim >= 3 else int(inputs_embeds.shape[0])

    if past_key_values is None and seq_len is not None and seq_len > 1:
        return "prefill"
    if past_key_values is not None or (seq_len is not None and seq_len <= 1):
        return "decode"
    return "other"


def _accumulate_runtime_seconds(runtime_state: dict, stage: str, elapsed_seconds: float) -> None:
    runtime_state["forward_seconds_total"] += float(elapsed_seconds)
    runtime_state["forward_calls_total"] += 1
    if stage == "prefill":
        runtime_state["prefill_seconds_total"] += float(elapsed_seconds)
        runtime_state["prefill_calls_total"] += 1
    elif stage == "decode":
        runtime_state["decode_seconds_total"] += float(elapsed_seconds)
        runtime_state["decode_calls_total"] += 1
    else:
        runtime_state["other_forward_seconds_total"] += float(elapsed_seconds)
        runtime_state["other_forward_calls_total"] += 1


def _flush_runtime_events(runtime_state: dict, device: torch.device) -> None:
    pending = runtime_state.get("pending_events", [])
    if not pending:
        return
    _sync_device(device)
    for stage, start_event, end_event in pending:
        elapsed_seconds = float(start_event.elapsed_time(end_event)) / 1000.0
        _accumulate_runtime_seconds(runtime_state, stage, elapsed_seconds)
    pending.clear()


def _install_runtime_profiler(model, device: torch.device) -> dict:
    runtime_state = {
        "enabled": True,
        "use_cuda_events": device.type == "cuda",
        "pending_events": [],
        "forward_seconds_total": 0.0,
        "prefill_seconds_total": 0.0,
        "decode_seconds_total": 0.0,
        "other_forward_seconds_total": 0.0,
        "generate_seconds_total": 0.0,
        "forward_calls_total": 0,
        "prefill_calls_total": 0,
        "decode_calls_total": 0,
        "other_forward_calls_total": 0,
        "generate_calls_total": 0,
        "samples_profiled_total": 0,
        "peak_gpu_memory_allocated_bytes": 0,
        "peak_gpu_memory_reserved_bytes": 0,
    }

    original_forward = model.forward

    def timed_forward(self, *args, **kwargs):
        stage = _runtime_stage_from_inputs(args, kwargs)
        if runtime_state["use_cuda_events"]:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            output = original_forward(*args, **kwargs)
            end_event.record()
            runtime_state["pending_events"].append((stage, start_event, end_event))
            return output

        start_time = time.perf_counter()
        output = original_forward(*args, **kwargs)
        elapsed_seconds = time.perf_counter() - start_time
        _accumulate_runtime_seconds(runtime_state, stage, elapsed_seconds)
        return output

    timed_forward.__signature__ = inspect.signature(original_forward)
    model.forward = types.MethodType(timed_forward, model)
    return runtime_state


def _summarize_runtime_metrics(runtime_state: dict) -> dict:
    profiled_samples = int(runtime_state.get("samples_profiled_total", 0))
    generate_calls = int(runtime_state.get("generate_calls_total", 0))
    prefill_calls = int(runtime_state.get("prefill_calls_total", 0))
    generate_seconds_total = float(runtime_state.get("generate_seconds_total", 0.0))
    prefill_seconds_total = float(runtime_state.get("prefill_seconds_total", 0.0))
    decode_seconds_total = float(runtime_state.get("decode_seconds_total", 0.0))

    metrics = {
        "runtime_generate_seconds_total": generate_seconds_total,
        "runtime_prefill_seconds_total": prefill_seconds_total,
        "runtime_decode_seconds_total": decode_seconds_total,
        "runtime_forward_seconds_total": float(runtime_state.get("forward_seconds_total", 0.0)),
        "runtime_generate_calls_total": generate_calls,
        "runtime_prefill_calls_total": prefill_calls,
        "runtime_decode_calls_total": int(runtime_state.get("decode_calls_total", 0)),
        "runtime_samples_profiled_total": profiled_samples,
        "runtime_e2e_seconds_per_batch": (generate_seconds_total / generate_calls) if generate_calls > 0 else None,
        "runtime_prefill_seconds_per_batch": (prefill_seconds_total / prefill_calls) if prefill_calls > 0 else None,
        "runtime_e2e_seconds_per_sample": (generate_seconds_total / profiled_samples) if profiled_samples > 0 else None,
        "runtime_prefill_seconds_per_sample": (prefill_seconds_total / profiled_samples) if profiled_samples > 0 else None,
        "runtime_samples_per_second": (profiled_samples / generate_seconds_total) if generate_seconds_total > 0 else None,
        "runtime_peak_gpu_memory_allocated_mb": float(runtime_state.get("peak_gpu_memory_allocated_bytes", 0)) / (1024.0 * 1024.0),
        "runtime_peak_gpu_memory_reserved_mb": float(runtime_state.get("peak_gpu_memory_reserved_bytes", 0)) / (1024.0 * 1024.0),
    }
    return metrics


def _serialize_trace_value(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [_serialize_trace_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize_trace_value(v) for k, v in value.items()}
    return value


def _normalize_image_size(image_size):
    if image_size is None:
        return None
    if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
        return [int(image_size[0]), int(image_size[1])]
    return None


def _save_preview_image(image, output_path: Path, max_side: int = 640) -> str | None:
    if image is None or not isinstance(image, Image.Image):
        return None
    preview = image.convert("RGB").copy()
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    preview.thumbnail((max_side, max_side), resample)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path, format="PNG")
    resolved_path = output_path.resolve()
    try:
        return resolved_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)


def _resolve_row_sample_id(row, dataset_name: str, idx: int) -> str:
    return str(
        row.get("questionId")
        or row.get("question_id")
        or row.get("sample_id")
        or row.get("id")
        or f"{dataset_name}:{idx}"
    )


def _resolve_qacr_tf_profile(
    dataset_name: str,
    profile: str,
    attn_weight: float,
    query_weight: float,
    energy_weight: float,
) -> dict:
    resolved = {
        "profile_requested": str(profile),
        "profile_applied": "manual",
        "attn_weight": float(attn_weight),
        "query_weight": float(query_weight),
        "energy_weight": float(energy_weight),
    }
    if str(profile).lower() != "auto":
        return resolved

    dataset_key = str(dataset_name).strip().lower()
    # Directional 100-sample sweeps indicate that DocVQA-like document tasks
    # prefer a stronger query contribution, while general VQA-style tasks are
    # more stable with a slightly more attention-heavy blend.
    if dataset_key in {"docvqa", "chartqa"}:
        resolved.update(
            profile_applied="auto_doc",
            attn_weight=0.55,
            query_weight=0.30,
            energy_weight=float(energy_weight),
        )
        return resolved
    if dataset_key in {"textvqa", "vqav2", "gqa", "mme", "pope"}:
        resolved.update(
            profile_applied="auto_general",
            attn_weight=0.70,
            query_weight=0.30,
            energy_weight=float(energy_weight),
        )
        return resolved
    resolved["profile_applied"] = "auto_fallback_manual"
    return resolved


def _infer_qacr_tf_model_scale_bucket(model_path: str, num_layers: int) -> str:
    path_key = str(model_path or "").lower()
    for pattern, bucket in [
        (r"(?:^|[^0-9])(?:0\.8|08)b(?:[^0-9]|$)", "0.8b"),
        (r"(?:^|[^0-9])(?:1\.5|15)b(?:[^0-9]|$)", "1.5b"),
        (r"(?:^|[^0-9])(?:3|3\.0)b(?:[^0-9]|$)", "3b"),
        (r"(?:^|[^0-9])(?:4|4\.0)b(?:[^0-9]|$)", "4b"),
        (r"(?:^|[^0-9])(?:7|7\.0)b(?:[^0-9]|$)", "7b"),
        (r"(?:^|[^0-9])(?:8|8\.0)b(?:[^0-9]|$)", "8b"),
        (r"(?:^|[^0-9])(?:32|32\.0)b(?:[^0-9]|$)", "32b"),
    ]:
        if re.search(pattern, path_key):
            return bucket

    if int(num_layers) <= 28:
        return "0.8b"
    if int(num_layers) <= 40:
        return "4b"
    if int(num_layers) <= 56:
        return "7b"
    return "large"


def _resolve_qacr_tf_exec_backend(
    backend: str,
    *,
    model_scale_bucket: str,
) -> str:
    requested = str(backend or "auto").strip().lower()
    if requested != "auto":
        return requested
    return "delete"


def _resolve_qacr_tf_score_mode(
    score_mode: str,
    *,
    model_scale_bucket: str,
) -> str:
    requested = str(score_mode or "auto").strip().lower()
    if requested != "auto":
        return requested
    return "no_energy" if model_scale_bucket in {"0.8b", "1.5b", "3b"} else "adaptive_no_energy_v2"


def _resolve_qacr_tf_query_gate_mode(
    gate_mode: str,
    *,
    model_scale_bucket: str,
) -> str:
    requested = str(gate_mode or "auto").strip().lower()
    if requested != "auto":
        return requested
    return "off" if model_scale_bucket in {"0.8b", "1.5b", "3b"} else "v2"


def _resolve_qacr_tf_layer(
    layer: int,
    keep_ratio: float,
    policy: str,
    *,
    dataset_name: str = "",
    num_layers: int = 0,
    model_scale_bucket: str = "",
    layer_types: list[str] | None = None,
) -> dict:
    normalized_layer_types = [str(item) for item in (layer_types or [])]
    full_attention_layers = [
        idx for idx, layer_type in enumerate(normalized_layer_types) if layer_type == "full_attention"
    ]

    def _snap_to_full_attention(target_layer: int) -> tuple[int, str | None]:
        target_layer = max(0, min(int(target_layer), max(int(num_layers) - 1, 0)))
        if not full_attention_layers:
            layer_type = None
            if 0 <= target_layer < len(normalized_layer_types):
                layer_type = normalized_layer_types[target_layer]
            return target_layer, layer_type
        snapped = min(full_attention_layers, key=lambda idx: (abs(idx - target_layer), idx))
        return snapped, normalized_layer_types[snapped]

    resolved = {
        "layer_requested": int(layer),
        "layer_applied": int(layer),
        "layer_policy_requested": str(policy),
        "layer_policy": str(policy),
        "model_num_layers": int(num_layers),
        "model_scale_bucket": str(model_scale_bucket),
        "layer_ratio_applied": None,
        "layer_index_applied": int(layer),
        "layer_type_applied": None,
        "full_attention_layers": full_attention_layers,
    }
    policy_key = str(policy).lower()
    if policy_key == "auto":
        policy_key = "budget_auto" if model_scale_bucket in {"0.8b", "1.5b", "3b"} else "depth_auto"
        resolved["layer_policy"] = policy_key
    if policy_key == "manual":
        snapped_layer, snapped_type = _snap_to_full_attention(int(layer))
        resolved["layer_applied"] = int(snapped_layer)
        resolved["layer_index_applied"] = int(snapped_layer)
        resolved["layer_type_applied"] = snapped_type
        return resolved

    if policy_key == "budget_auto":
        requested_layer = 7 if float(keep_ratio) >= 0.60 else 3
        snapped_layer, snapped_type = _snap_to_full_attention(requested_layer)
        resolved["layer_applied"] = int(snapped_layer)
        resolved["layer_index_applied"] = int(resolved["layer_applied"])
        resolved["layer_type_applied"] = snapped_type
        if int(num_layers) > 0:
            resolved["layer_ratio_applied"] = float(resolved["layer_applied"]) / max(float(num_layers - 1), 1.0)
        return resolved

    if policy_key != "depth_auto":
        return resolved

    layer_count = max(int(num_layers), 1)
    dataset_key = str(dataset_name or "").strip().lower()
    if model_scale_bucket in {"4b", "7b", "8b", "32b", "large"}:
        # Qwen3.5-4B has 32 language layers here; the verified late-compression
        # winner is manual L19, i.e. 19 / 31 ~= 0.61 normalized depth.
        base_ratio = 0.61
    elif float(keep_ratio) >= 0.60:
        base_ratio = 0.58
    elif float(keep_ratio) >= 0.40:
        base_ratio = 0.34
    else:
        base_ratio = 0.18

    dataset_offset = 0.0
    if model_scale_bucket not in {"4b", "7b", "8b", "32b", "large"}:
        if dataset_key == "docvqa":
            dataset_offset = 0.08
        elif dataset_key == "chartqa":
            dataset_offset = 0.04
        elif dataset_key in {"textvqa", "vqav2", "gqa", "mme", "pope", "mmmu"}:
            dataset_offset = 0.0

    ratio = min(max(base_ratio + dataset_offset, 0.05), 0.85)
    requested_layer = int(round(ratio * max(layer_count - 1, 1)))
    requested_layer = max(0, min(requested_layer, layer_count - 1))
    layer_applied, layer_type_applied = _snap_to_full_attention(requested_layer)
    resolved.update(
        layer_policy="depth_auto",
        layer_applied=layer_applied,
        layer_ratio_applied=float(ratio),
        layer_index_applied=int(layer_applied),
        layer_type_applied=layer_type_applied,
    )
    return resolved


SAFE_EXTERNAL_SOTA_BATCH_METHODS = {"visionzip", "vispruner", "sparsevlm"}


def _reset_external_sota_state(model, method: str) -> None:
    if method == "original":
        return

    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = None
    model._sota_active_keep_indices = None
    if hasattr(model, "_sota_active_keep_mask"):
        model._sota_active_keep_mask = None
    model._sota_cache_length_offset = 0

    if hasattr(model, "_qacr_sota_visual_mask"):
        model._qacr_sota_visual_mask = None
    if hasattr(model, "_visionzip_active_keep_indices"):
        model._visionzip_active_keep_indices = None
    if hasattr(model, "_visionzip_active_keep_mask"):
        model._visionzip_active_keep_mask = None
    if hasattr(model, "_visionzip_cache_length_offset"):
        model._visionzip_cache_length_offset = 0
    if hasattr(model, "_vispruner_active_keep_indices"):
        model._vispruner_active_keep_indices = None
    if hasattr(model, "_vispruner_active_keep_mask"):
        model._vispruner_active_keep_mask = None
    if hasattr(model, "_vispruner_cache_length_offset"):
        model._vispruner_cache_length_offset = 0
    if hasattr(model, "_sparsevlm_visual_mask"):
        model._sparsevlm_visual_mask = None
    if hasattr(model, "_sparsevlm_text_mask"):
        model._sparsevlm_text_mask = None
    if hasattr(model, "_sota_last_trace"):
        model._sota_last_trace = None
    if hasattr(model, "_qacr_tf_last_trace"):
        model._qacr_tf_last_trace = None
    if hasattr(model, "_qacr_tf_batch_meta"):
        model._qacr_tf_batch_meta = None


def _resolve_sota_batch_compute(model, method: str, configured_compute: float) -> tuple[float, bool]:
    batch_compute = 1.0
    if (
        method != "original"
        and getattr(model, "_sota_compute_ratio", None) is not None
        and getattr(model, "_sota_prune_events", 0) > 0
    ):
        batch_compute = float(model._sota_compute_ratio)
        if method != "original":
            batch_compute = min(batch_compute, configured_compute)
        return batch_compute, False

    if (
        method != "original"
        and getattr(model, "_sota_prune_events", 0) > 0
        and getattr(model, "_sota_tracked_original_length", 0) > 0
    ):
        pruned = model._sota_tracked_pruned_length
        orig = model._sota_tracked_original_length
        tracked_ratio = float(pruned) / float(orig)
        if tracked_ratio > 0:
            batch_compute = min(batch_compute, tracked_ratio)
            if method != "original":
                batch_compute = min(batch_compute, configured_compute)
        return batch_compute, False

    return batch_compute, method != "original"


def _infer_sample_image_segments(
    image_sizes_batch,
    image_grid_thw: torch.Tensor | None,
    pixel_values: torch.Tensor | None = None,
):
    num_samples = len(image_sizes_batch)
    if image_grid_thw is None:
        return [None] * num_samples

    total_grid_rows = int(image_grid_thw.shape[0])
    image_counts = []
    for sample_images in image_sizes_batch:
        if isinstance(sample_images, list):
            image_counts.append(len(sample_images))
        else:
            image_counts.append(1 if sample_images is not None else 0)

    counted_rows = sum(image_counts)
    if counted_rows == 0 and total_grid_rows == num_samples:
        image_counts = [1] * num_samples
    elif counted_rows != total_grid_rows:
        if total_grid_rows == num_samples:
            image_counts = [1] * num_samples
        else:
            raise ValueError(
                f"Cannot align image_grid_thw rows ({total_grid_rows}) with per-sample image counts ({image_counts})."
            )

    segments = []
    grid_cursor = 0
    pixel_cursor = 0
    for count in image_counts:
        row_start = grid_cursor
        row_end = grid_cursor + count
        grid_rows = image_grid_thw[row_start:row_end]
        sample_pixel_rows = 0
        if pixel_values is not None and count > 0:
            sample_pixel_rows = int(grid_rows.to(torch.int64).prod(dim=1).sum().item())
        segments.append((row_start, row_end, pixel_cursor, pixel_cursor + sample_pixel_rows))
        grid_cursor = row_end
        pixel_cursor += sample_pixel_rows

    if grid_cursor != total_grid_rows:
        raise ValueError(f"Unconsumed image_grid_thw rows: expected {total_grid_rows}, used {grid_cursor}.")
    if pixel_values is not None and pixel_cursor != int(pixel_values.shape[0]):
        raise ValueError(
            f"Unconsumed pixel_values rows: expected {int(pixel_values.shape[0])}, used {pixel_cursor}."
        )
    return segments


def _build_safe_layout_signature(
    sample_idx: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    image_segments,
):
    seq_len = int(input_ids.shape[1])
    valid_len = int(attention_mask[sample_idx].sum().item()) if attention_mask is not None else seq_len
    valid_start = max(seq_len - valid_len, 0)

    mm_signature = None
    if mm_token_type_ids is not None:
        mm_signature = (
            mm_token_type_ids[sample_idx, valid_start:]
            .to(dtype=torch.int16)
            .contiguous()
            .cpu()
            .numpy()
            .tobytes()
        )

    image_signature = ()
    if image_grid_thw is not None and image_segments:
        row_start, row_end, _, _ = image_segments[sample_idx]
        image_rows = image_grid_thw[row_start:row_end].cpu().tolist()
        image_signature = tuple(tuple(int(x) for x in row) for row in image_rows)

    return (valid_len, mm_signature, image_signature)


def _plan_safe_subgroups(
    method: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    mm_token_type_ids: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    image_sizes_batch,
    pixel_values: torch.Tensor | None = None,
):
    batch_size = int(input_ids.shape[0])
    singleton_groups = [[idx] for idx in range(batch_size)]
    if method not in SAFE_EXTERNAL_SOTA_BATCH_METHODS or batch_size <= 1:
        return singleton_groups if method in SAFE_EXTERNAL_SOTA_BATCH_METHODS else [list(range(batch_size))], None
    if attention_mask is None or mm_token_type_ids is None or image_grid_thw is None:
        return [list(range(batch_size))], None

    image_segments = _infer_sample_image_segments(
        image_sizes_batch=image_sizes_batch,
        image_grid_thw=image_grid_thw,
        pixel_values=pixel_values,
    )
    grouped_indices = {}
    ordered_signatures = []
    for sample_idx in range(batch_size):
        signature = _build_safe_layout_signature(
            sample_idx=sample_idx,
            input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            image_segments=image_segments,
        )
        if signature not in grouped_indices:
            grouped_indices[signature] = []
            ordered_signatures.append(signature)
        grouped_indices[signature].append(sample_idx)

    return [grouped_indices[sig] for sig in ordered_signatures], image_segments


def _build_grouped_subbatch(
    input_ids: torch.Tensor,
    tensor_batch: dict,
    sample_indices,
    image_segments,
):
    batch_size = int(input_ids.shape[0])
    index_tensor = torch.tensor(sample_indices, dtype=torch.long, device=input_ids.device)
    sub_attention_mask = tensor_batch["attention_mask"].index_select(0, index_tensor)
    sub_seq_len = int(sub_attention_mask.sum(dim=1).max().item()) if sub_attention_mask.numel() > 0 else int(input_ids.shape[1])
    sub_seq_len = max(sub_seq_len, 1)

    sub_input_ids = input_ids.index_select(0, index_tensor)[..., -sub_seq_len:].contiguous()
    sub_tensor_batch = {}
    for key, value in tensor_batch.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key == "image_grid_thw":
            pieces = []
            for sample_idx in sample_indices:
                row_start, row_end, _, _ = image_segments[sample_idx]
                pieces.append(value[row_start:row_end])
            sub_tensor_batch[key] = (
                torch.cat(pieces, dim=0).contiguous()
                if pieces
                else value.new_empty((0,) + tuple(value.shape[1:]))
            )
            continue
        if key == "pixel_values":
            pieces = []
            for sample_idx in sample_indices:
                _, _, pixel_start, pixel_end = image_segments[sample_idx]
                pieces.append(value[pixel_start:pixel_end])
            sub_tensor_batch[key] = (
                torch.cat(pieces, dim=0).contiguous()
                if pieces
                else value.new_empty((0,) + tuple(value.shape[1:]))
            )
            continue
        if value.ndim >= 1 and value.shape[0] == batch_size:
            sub_value = value.index_select(0, index_tensor)
            if value.ndim >= 2 and value.shape[-1] == input_ids.shape[1]:
                sub_value = sub_value[..., -sub_seq_len:]
            sub_tensor_batch[key] = sub_value.contiguous()
            continue
        sub_tensor_batch[key] = value

    return sub_input_ids, sub_tensor_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to Qwen3.5-VL")
    parser.add_argument(
        "--dataset",
        type=str,
        default="vqav2",
        choices=["vqav2", "textvqa", "pope", "docvqa", "chartqa", "gqa", "mme", "mmmu"],
    )
    parser.add_argument("--local-data-dir", type=str, default=DEFAULT_LOCAL_DATA_DIR)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit eval samples (e.g. 500 for fast eval)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--safe-grouped-batching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Experimental: for VisionZip / SparseVLM / VisPruner, split a loader batch into "
            "layout-homogeneous sub-batches and fall back to smaller groups automatically. "
            "Disabled by default because batch sensitivity is still being validated per dataset."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers per evaluation process")
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch_factor (only used when num_workers > 0)",
    )
    parser.add_argument(
        "--no-persistent-workers",
        action="store_true",
        help="Disable DataLoader persistent_workers",
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable DataLoader pin_memory",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temp (0 for greedy)")
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--official-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use benchmark-oriented prompts, post-processing, and official sampling presets.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3.5 thinking mode in the chat template and official sampling preset.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed for reproducible evaluation.")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable deterministic torch behavior for stable reproducibility.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="fastv",
        choices=["fastv", "lvpruning", "visionzip", "sparsevlm", "vispruner", "shortv", "original", "crop", "spider", "qacr_tf"],
        help="SOTA method to apply",
    )
    parser.add_argument("--keep-ratio", type=float, default=0.45, help="Keep ratio for FastV")
    parser.add_argument("--k-layer", type=int, default=3, help="Layer K for FastV")
    parser.add_argument("--layer-indices", type=str, default="", help="Comma-separated prune layer indices for LVPruning.")
    parser.add_argument("--keep-ratios", type=str, default="", help="Comma-separated keep ratios for LVPruning.")
    parser.add_argument("--dominant-ratio", type=float, default=0.45, help="Dominant token keep ratio for VisionZip")
    parser.add_argument("--contextual-ratio", type=float, default=0.05, help="Contextual token keep ratio for VisionZip")
    parser.add_argument("--retained-tokens", type=int, default=128, help="SparseVLM retained token count setting")
    parser.add_argument("--important-ratio", type=float, default=0.5, help="VisPruner important token ratio")
    parser.add_argument(
        "--vispruner-target-compute",
        type=float,
        default=None,
        help="Optional target mean compute ratio for VisPruner. When set, retained tokens are computed per sample.",
    )
    parser.add_argument(
        "--vispruner-min-retained-tokens",
        type=int,
        default=1,
        help="Lower bound for per-sample VisPruner retained visual tokens when using --vispruner-target-compute.",
    )
    parser.add_argument(
        "--vispruner-max-retained-tokens",
        type=int,
        default=None,
        help="Optional upper bound for per-sample VisPruner retained visual tokens when using --vispruner-target-compute.",
    )
    parser.add_argument("--replaced-layers", type=str, default="", help="Comma-separated ShortV replaced layers. Empty uses default schedule.")
    parser.add_argument("--qacr-tf-layer", type=int, default=3, help="Prune layer for QACR-TF.")
    parser.add_argument(
        "--qacr-tf-layer-policy",
        type=str,
        default="auto",
        choices=["auto", "manual", "budget_auto", "depth_auto"],
        help="Layer policy for QACR-TF. auto preserves budget_auto on 0.8B and uses depth_auto on 4B+.",
    )
    parser.add_argument("--qacr-tf-keep-ratio", type=float, default=0.45, help="Keep ratio for QACR-TF.")
    parser.add_argument("--qacr-tf-query-tail-tokens", type=int, default=64, help="Tail text tokens used as query anchor in QACR-TF.")
    parser.add_argument("--qacr-tf-attn-weight", type=float, default=0.55, help="Attention proxy weight in QACR-TF scoring.")
    parser.add_argument("--qacr-tf-query-weight", type=float, default=0.30, help="Query similarity weight in QACR-TF scoring.")
    parser.add_argument("--qacr-tf-energy-weight", type=float, default=0.15, help="Token energy weight in QACR-TF scoring.")
    parser.add_argument(
        "--qacr-tf-profile",
        type=str,
        default="auto",
        choices=["auto", "manual"],
        help="QACR-TF weight profile. auto applies dataset-family presets; manual uses the provided attn/query/energy weights.",
    )
    parser.add_argument(
        "--qacr-tf-score-mode",
        type=str,
        default="auto",
        choices=[
            "auto",
            "full",
            "attn_only",
            "query_only",
            "energy_only",
            "attn_query",
            "adaptive_attn_query",
            "attn_energy",
            "query_energy",
            "no_query",
            "no_attn",
            "no_energy",
            "adaptive_no_energy",
            "adaptive_no_energy_v2",
            "random",
        ],
        help="Named scoring recipe for QACR-TF. auto resolves to no_energy on 0.8B and adaptive_no_energy_v2 on 4B+.",
    )
    parser.add_argument(
        "--qacr-tf-query-gate-mode",
        type=str,
        default="auto",
        choices=["auto", "off", "v1", "v2"],
        help="Override query reliability gating. auto keeps 0.8B ungated and enables v2 on 4B+ when using backend auto.",
    )
    parser.add_argument(
        "--qacr-tf-exec-backend",
        type=str,
        default="auto",
        choices=["auto", "delete", "merge"],
        help="Execution backend for QACR-TF. auto uses delete across scales; merge is retained for ablation.",
    )
    parser.add_argument(
        "--qacr-tf-anchor-ratio",
        type=float,
        default=0.60,
        help="Anchor-token share inside QACR-TF merge backend.",
    )
    parser.add_argument(
        "--qacr-tf-context-ratio",
        type=float,
        default=0.20,
        help="Contextual-token share inside QACR-TF merge backend.",
    )
    parser.add_argument(
        "--qacr-tf-coverage-rescue-ratio",
        type=float,
        default=0.10,
        help="Coverage-rescue share for OCR/document-like tasks inside QACR-TF merge backend.",
    )
    parser.add_argument(
        "--qacr-tf-layout-merge-mode",
        type=str,
        default="off",
        choices=["off", "sequence", "grid_auto"],
        help="Optional locality constraint for QACR-TF merge assignment. Off preserves existing behavior.",
    )
    parser.add_argument(
        "--qacr-tf-layout-merge-weight",
        type=float,
        default=0.0,
        help="Strength of locality-aware merge assignment in the QACR-TF merge backend.",
    )
    parser.add_argument(
        "--qacr-tf-layout-coverage-ratio",
        type=float,
        default=0.0,
        help="Small share of retained visual tokens reserved for layout coverage anchors in QACR-TF merge.",
    )
    parser.add_argument(
        "--qacr-tf-use-true-visual-mask",
        action="store_true",
        help="Use mm_token_type_ids to identify exact visual token positions for QACR-TF when batch_size=1. Batched runs fall back to the heuristic mask.",
    )
    parser.add_argument(
        "--qacr-tf-dump-selection-dir",
        type=str,
        default="",
        help="Deprecated alias for --dump-selection-dir. Optional directory to dump per-sample selection traces.",
    )
    parser.add_argument(
        "--qacr-tf-dump-selection-limit",
        type=int,
        default=0,
        help="Deprecated alias for --dump-selection-limit. Non-positive means dump all encountered samples.",
    )
    parser.add_argument(
        "--dump-selection-dir",
        type=str,
        default="",
        help="Optional directory to dump per-sample selection traces for qualitative analysis.",
    )
    parser.add_argument(
        "--dump-selection-limit",
        type=int,
        default=0,
        help="Maximum number of per-sample selection traces to dump. Non-positive means dump all encountered samples.",
    )
    parser.add_argument("--out-dir", type=str, default="checkpoints/sota_eval", help="Directory to save eval_results.json")
    parser.add_argument("--out-file", type=str, default=None, help="Optional explicit JSON output path.")
    parser.add_argument(
        "--profile-runtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Profile prefill/decode/generation runtime and peak GPU memory during evaluation.",
    )
    parser.add_argument(
        "--protocol-name",
        type=str,
        default="",
        help="Optional benchmark protocol label written into the output json for paper-facing runs.",
    )
    parser.add_argument(
        "--table-block",
        type=str,
        default="",
        help="Optional table block label, e.g. Full Compute / High Compute / Mid Compute / Low Compute.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional run tag written into the output json to identify a specific benchmark sweep.",
    )
    parser.add_argument("--shard-id", type=int, default=0, help="0-based shard index for multi-GPU parallel evaluation")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards for multi-GPU parallel evaluation")
    parser.add_argument(
        "--order-independent-sampling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When sampling is enabled, reseed each generate() call from the subgroup sample_ids so "
            "bs=1 / sharded runs remain reproducible across different scheduling orders."
        ),
    )
    parser.add_argument(
        "--sample-ids",
        type=str,
        default="",
        help="Optional comma-separated sample_id list for targeted qualitative reruns.",
    )
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard-id must satisfy 0 <= shard-id < num-shards")

    _set_reproducibility(args.seed, args.deterministic)

    selection_dump_dir = str(args.dump_selection_dir or args.qacr_tf_dump_selection_dir or "").strip()
    selection_dump_limit = (
        int(args.dump_selection_limit)
        if int(args.dump_selection_limit) > 0 or bool(args.dump_selection_dir)
        else int(args.qacr_tf_dump_selection_limit)
    )
    target_sample_ids = [sid.strip() for sid in str(args.sample_ids or "").split(",") if sid.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    if selection_dump_dir:
        os.makedirs(selection_dump_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    logger.info("Loading VLM from %s ...", args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float16, device_map="cuda:0")
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)
    if hasattr(model.model, "language_model"):
        qacr_tf_num_layers = len(model.model.language_model.layers)
        qacr_tf_layer_types = [
            str(getattr(layer, "layer_type", "")) for layer in model.model.language_model.layers
        ]
    elif hasattr(model, "language_model"):
        qacr_tf_num_layers = len(model.language_model.layers)
        qacr_tf_layer_types = [str(getattr(layer, "layer_type", "")) for layer in model.language_model.layers]
    else:
        qacr_tf_num_layers = 0
        qacr_tf_layer_types = []
    qacr_tf_model_scale_bucket = _infer_qacr_tf_model_scale_bucket(args.model, qacr_tf_num_layers)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    resolved_qacr_tf = None
    resolved_qacr_tf_layer = None

    if args.method == "fastv":
        logger.info(f"Applying FastV patch at layer {args.k_layer} with keep_ratio {args.keep_ratio}")
        apply_fastv(
            model,
            prune_layer_idx=args.k_layer,
            keep_ratio=args.keep_ratio,
            capture_trace=bool(selection_dump_dir),
        )
        configured_compute = float(args.keep_ratio)
    elif args.method == "lvpruning":
        layer_indices = [3, 7, 11]
        keep_ratios = [0.8, 0.6, 0.45]
        if args.layer_indices.strip():
            layer_indices = [int(x) for x in args.layer_indices.split(",") if x.strip()]
        if args.keep_ratios.strip():
            keep_ratios = [float(x) for x in args.keep_ratios.split(",") if x.strip()]
        if len(layer_indices) != len(keep_ratios):
            raise ValueError("--layer-indices and --keep-ratios must have the same length for lvpruning.")
        logger.info("Applying LVPruning patch with layers=%s keep_ratios=%s", layer_indices, keep_ratios)
        apply_lvpruning(
            model,
            prune_layer_indices=layer_indices,
            keep_ratios=keep_ratios,
            capture_trace=bool(selection_dump_dir),
        )
        configured_compute = float(keep_ratios[-1])
    elif args.method == "crop":
        logger.info(f"Applying CROP-like proxy with keep_ratio {args.keep_ratio}")
        apply_crop(model, keep_ratio=args.keep_ratio)
        configured_compute = float(args.keep_ratio)
    elif args.method == "spider":
        logger.info(f"Applying SPIDER-like proxy with keep_ratio {args.keep_ratio}")
        apply_spider(
            model,
            prune_layer_idx=args.k_layer,
            keep_ratio=args.keep_ratio,
            capture_trace=bool(selection_dump_dir),
        )
        configured_compute = float(args.keep_ratio)
    elif args.method == "visionzip":
        logger.info(
            "Applying VisionZip patch with dominant_ratio %.3f and contextual_ratio %.3f",
            args.dominant_ratio,
            args.contextual_ratio,
        )
        apply_visionzip(
            model,
            dominant_keep_ratio=args.dominant_ratio,
            contextual_keep_ratio=args.contextual_ratio,
            capture_trace=bool(selection_dump_dir),
        )
        configured_compute = float(args.dominant_ratio + args.contextual_ratio)
    elif args.method == "sparsevlm":
        logger.info("Applying SparseVLM patch with retained_tokens=%d", args.retained_tokens)
        apply_sparsevlm(model, retained_tokens=args.retained_tokens)
        configured_compute = float(args.retained_tokens) / 576.0
    elif args.method == "vispruner":
        logger.info(
            "Applying VisPruner patch with retained_tokens=%d important_ratio=%.3f target_compute=%s",
            args.retained_tokens,
            args.important_ratio,
            "None" if args.vispruner_target_compute is None else f"{args.vispruner_target_compute:.3f}",
        )
        apply_vispruner(
            model,
            retained_tokens=args.retained_tokens,
            important_ratio=args.important_ratio,
            target_compute=args.vispruner_target_compute,
            min_retained_tokens=args.vispruner_min_retained_tokens,
            max_retained_tokens=args.vispruner_max_retained_tokens,
        )
        # Keep this uncapped so logged compute reflects true realized ratio, especially
        # when dynamic per-sample retained tokens are used.
        configured_compute = 1.0
    elif args.method == "shortv":
        replaced_layers = None
        if args.replaced_layers.strip():
            replaced_layers = [int(x) for x in args.replaced_layers.split(",") if x.strip()]
        logger.info("Applying ShortV patch with replaced_layers=%s", replaced_layers if replaced_layers is not None else "default")
        apply_shortv(model, replaced_layers=replaced_layers)
        configured_compute = 1.0
    elif args.method == "qacr_tf":
        resolved_qacr_tf = _resolve_qacr_tf_profile(
            dataset_name=args.dataset,
            profile=args.qacr_tf_profile,
            attn_weight=args.qacr_tf_attn_weight,
            query_weight=args.qacr_tf_query_weight,
            energy_weight=args.qacr_tf_energy_weight,
        )
        resolved_qacr_tf["model_scale_bucket"] = qacr_tf_model_scale_bucket
        resolved_qacr_tf["model_num_layers"] = int(qacr_tf_num_layers)
        resolved_qacr_tf["score_mode"] = _resolve_qacr_tf_score_mode(
            args.qacr_tf_score_mode,
            model_scale_bucket=qacr_tf_model_scale_bucket,
        )
        resolved_qacr_tf["exec_backend"] = _resolve_qacr_tf_exec_backend(
            args.qacr_tf_exec_backend,
            model_scale_bucket=qacr_tf_model_scale_bucket,
        )
        resolved_qacr_tf["query_gate_mode"] = _resolve_qacr_tf_query_gate_mode(
            args.qacr_tf_query_gate_mode,
            model_scale_bucket=qacr_tf_model_scale_bucket,
        )
        resolved_qacr_tf_layer = _resolve_qacr_tf_layer(
            layer=args.qacr_tf_layer,
            keep_ratio=args.qacr_tf_keep_ratio,
            policy=args.qacr_tf_layer_policy,
            dataset_name=args.dataset,
            num_layers=qacr_tf_num_layers,
            model_scale_bucket=qacr_tf_model_scale_bucket,
            layer_types=qacr_tf_layer_types,
        )
        logger.info(
            "Applying QACR-TF patch layer=%d type=%s policy=%s ratio=%s keep_ratio=%.3f mode=%s gate=%s backend=%s profile=%s model_bucket=%s tail=%d true_visual_mask=%s weights(attn/query/energy)=%.2f/%.2f/%.2f",
            resolved_qacr_tf_layer["layer_applied"],
            resolved_qacr_tf_layer.get("layer_type_applied"),
            resolved_qacr_tf_layer["layer_policy"],
            "None" if resolved_qacr_tf_layer.get("layer_ratio_applied") is None else f"{resolved_qacr_tf_layer['layer_ratio_applied']:.3f}",
            args.qacr_tf_keep_ratio,
            resolved_qacr_tf["score_mode"],
            resolved_qacr_tf["query_gate_mode"],
            resolved_qacr_tf["exec_backend"],
            resolved_qacr_tf["profile_applied"],
            qacr_tf_model_scale_bucket,
            args.qacr_tf_query_tail_tokens,
            args.qacr_tf_use_true_visual_mask,
            resolved_qacr_tf["attn_weight"],
            resolved_qacr_tf["query_weight"],
            resolved_qacr_tf["energy_weight"],
        )
        apply_qacr_tf(
            model,
            prune_layer_idx=resolved_qacr_tf_layer["layer_applied"],
            keep_ratio=args.qacr_tf_keep_ratio,
            query_tail_tokens=args.qacr_tf_query_tail_tokens,
            attn_weight=resolved_qacr_tf["attn_weight"],
            query_weight=resolved_qacr_tf["query_weight"],
            energy_weight=resolved_qacr_tf["energy_weight"],
            score_mode=resolved_qacr_tf["score_mode"],
            query_gate_mode=resolved_qacr_tf["query_gate_mode"],
            exec_backend=resolved_qacr_tf["exec_backend"],
            anchor_ratio=args.qacr_tf_anchor_ratio,
            contextual_ratio=args.qacr_tf_context_ratio,
            coverage_rescue_ratio=args.qacr_tf_coverage_rescue_ratio,
            layout_merge_mode=args.qacr_tf_layout_merge_mode,
            layout_merge_weight=args.qacr_tf_layout_merge_weight,
            layout_coverage_ratio=args.qacr_tf_layout_coverage_ratio,
            dataset_name=args.dataset,
            use_true_visual_mask=args.qacr_tf_use_true_visual_mask,
            capture_trace=bool(selection_dump_dir),
        )
        configured_compute = float(args.qacr_tf_keep_ratio)
    else:
        logger.info("No patch applied, running original model.")
        configured_compute = 1.0

    runtime_state = None
    if args.profile_runtime:
        runtime_state = _install_runtime_profiler(model, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        logger.info("Runtime profiling enabled for this evaluation run.")

    logger.info("Loading evaluation dataset ...")
    ds = VQADataset(
        dataset_name=args.dataset,
        split="eval",
        max_samples=args.max_samples,
        streaming=False,
        local_dir=args.local_data_dir,
    )
    if target_sample_ids:
        target_id_set = set(target_sample_ids)
        candidate_rows = getattr(ds, "samples", None)
        if candidate_rows is None:
            raise ValueError("Current dataset object does not expose raw samples for sample-id filtering.")
        matched_indices = []
        for idx in range(len(candidate_rows)):
            row = candidate_rows[idx]
            if _resolve_row_sample_id(row, args.dataset, idx) in target_id_set:
                matched_indices.append(idx)
        if not matched_indices:
            raise ValueError(f"No sample_ids matched in dataset {args.dataset}: {sorted(target_id_set)}")
        ds = Subset(ds, matched_indices)
        logger.info(
            "Applied sample-id filter: selected %d samples from dataset %s for ids=%s",
            len(matched_indices),
            args.dataset,
            sorted(target_id_set),
        )
    if args.num_shards > 1:
        shard_indices = list(range(args.shard_id, len(ds), args.num_shards))
        logger.info(
            "Applying dataset sharding: shard %d/%d, selected %d of %d samples",
            args.shard_id,
            args.num_shards,
            len(shard_indices),
            len(ds),
        )
        ds = Subset(ds, shard_indices)
    collate = lambda b: eval_collate_fn(
        b,
        processor,
        dataset_name=args.dataset,
        official_eval=args.official_eval,
        enable_thinking=args.enable_thinking,
        include_preview_images=bool(selection_dump_dir),
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": collate,
        "pin_memory": not args.no_pin_memory,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = not args.no_persistent_workers
    loader = DataLoader(ds, **loader_kwargs)

    results = []
    total_acc = 0.0
    total_raw_acc = 0.0
    total_compute = 0.0
    total_samples = 0
    no_prune_batches = 0
    eval_units_total = 0
    selection_dump_count = 0
    qacr_tf_extra_totals = {
        "realized_anchor_tokens": 0.0,
        "realized_contextual_tokens": 0.0,
        "realized_rescue_tokens": 0.0,
        "realized_layout_tokens": 0.0,
        "num_samples": 0,
    }
    safe_group_stats = {
        "groups_total": 0,
        "singleton_groups_total": 0,
        "multi_sample_groups_total": 0,
        "samples_grouped_total": 0,
        "samples_singleton_total": 0,
        "max_group_size": 0,
    }

    logger.info("Starting Evaluation ...")
    official_cfg = get_official_generation_config(
        args.dataset,
        enable_thinking=args.enable_thinking,
    ) if args.official_eval else {}
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else official_cfg.get("max_new_tokens", 32)
    temperature = args.temperature if args.temperature > 0 else official_cfg.get("temperature", 0.0)
    top_p = args.top_p if args.top_p is not None else official_cfg.get("top_p")
    top_k = args.top_k if args.top_k is not None else official_cfg.get("top_k")
    presence_penalty = args.presence_penalty if args.presence_penalty is not None else official_cfg.get("presence_penalty")
    repetition_penalty = (
        args.repetition_penalty if args.repetition_penalty is not None else official_cfg.get("repetition_penalty", 1.0)
    )
    do_sample = bool(official_cfg.get("do_sample")) if args.official_eval else (args.temperature > 0)
    if args.temperature > 0:
        do_sample = True
    if presence_penalty is not None:
        logger.warning(
            "Current local Transformers runtime does not accept presence_penalty in generate(); "
            "recording requested value %.3f but not applying it.",
            presence_penalty,
        )
    resolved_generation = {
        "official_eval": args.official_eval,
        "enable_thinking": args.enable_thinking,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "order_independent_sampling": bool(args.order_independent_sampling),
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "presence_penalty_applied": False,
        "repetition_penalty": repetition_penalty,
    }
    benchmark_protocol = {
        "protocol_name": str(args.protocol_name),
        "table_block": str(args.table_block),
        "run_tag": str(args.run_tag),
    }
    uses_safe_external_grouping = bool(args.safe_grouped_batching) and args.method in SAFE_EXTERNAL_SOTA_BATCH_METHODS
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc=f"Eval {args.method}")):
            input_ids = batch.pop("input_ids")
            gt_answers = batch.pop("_answers")
            gt_answer_lists = batch.pop("_answer_lists")
            questions = batch.pop("_questions")
            ocr_tokens_batch = batch.pop("_ocr_tokens")
            sample_ids = batch.pop("_sample_ids")
            question_types = batch.pop("_question_types")
            metadata_batch = batch.pop("_metadata")
            options_batch = batch.pop("_options")
            image_sizes_batch = batch.pop("_image_sizes", [None] * len(gt_answers))
            preview_images_batch = batch.pop("_preview_images", [None] * len(gt_answers))

            if uses_safe_external_grouping:
                subgroup_indices_list, image_segments = _plan_safe_subgroups(
                    method=args.method,
                    input_ids=input_ids,
                    attention_mask=batch.get("attention_mask"),
                    mm_token_type_ids=batch.get("mm_token_type_ids"),
                    image_grid_thw=batch.get("image_grid_thw"),
                    image_sizes_batch=image_sizes_batch,
                    pixel_values=batch.get("pixel_values"),
                )
            else:
                subgroup_indices_list = [list(range(len(gt_answers)))]
                image_segments = None

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": processor.tokenizer.pad_token_id if hasattr(processor, "tokenizer") else None,
            }
            if do_sample and temperature and temperature > 0:
                gen_kwargs["temperature"] = temperature
            if top_p is not None:
                gen_kwargs["top_p"] = top_p
            if top_k is not None:
                gen_kwargs["top_k"] = top_k
            if repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = repetition_penalty

            pred_strs = [None] * len(gt_answers)
            batch_selection_traces = [None] * len(gt_answers) if selection_dump_dir else None

            for subgroup_indices in subgroup_indices_list:
                if uses_safe_external_grouping:
                    group_size = len(subgroup_indices)
                    safe_group_stats["groups_total"] += 1
                    safe_group_stats["max_group_size"] = max(safe_group_stats["max_group_size"], group_size)
                    if group_size == 1:
                        safe_group_stats["singleton_groups_total"] += 1
                        safe_group_stats["samples_singleton_total"] += 1
                    else:
                        safe_group_stats["multi_sample_groups_total"] += 1
                        safe_group_stats["samples_grouped_total"] += group_size

                if image_segments is not None:
                    sub_input_ids, sub_batch = _build_grouped_subbatch(
                        input_ids=input_ids,
                        tensor_batch=batch,
                        sample_indices=subgroup_indices,
                        image_segments=image_segments,
                    )
                else:
                    sub_input_ids = input_ids
                    sub_batch = batch

                _reset_external_sota_state(model, args.method)

                sub_input_ids = sub_input_ids.to(device)
                for k, v in list(sub_batch.items()):
                    if isinstance(v, torch.Tensor):
                        sub_batch[k] = v.to(device)

                subgroup_sample_ids = [str(sample_ids[idx]) for idx in subgroup_indices]
                if do_sample and args.order_independent_sampling:
                    subgroup_seed = _derive_order_independent_seed(args.seed, subgroup_sample_ids)
                    _set_reproducibility(subgroup_seed, args.deterministic)

                if runtime_state is not None:
                    _sync_device(device)
                    batch_start_time = time.perf_counter()

                outputs = model.generate(
                    input_ids=sub_input_ids,
                    **sub_batch,
                    **gen_kwargs,
                )

                eval_units_total += 1

                if runtime_state is not None:
                    _sync_device(device)
                    runtime_state["generate_seconds_total"] += time.perf_counter() - batch_start_time
                    runtime_state["generate_calls_total"] += 1
                    runtime_state["samples_profiled_total"] += len(subgroup_indices)
                    _flush_runtime_events(runtime_state, device)
                    if device.type == "cuda":
                        runtime_state["peak_gpu_memory_allocated_bytes"] = max(
                            runtime_state["peak_gpu_memory_allocated_bytes"],
                            int(torch.cuda.max_memory_allocated(device)),
                        )
                        runtime_state["peak_gpu_memory_reserved_bytes"] = max(
                            runtime_state["peak_gpu_memory_reserved_bytes"],
                            int(torch.cuda.max_memory_reserved(device)),
                        )

                subgroup_compute, missing_prune = _resolve_sota_batch_compute(
                    model=model,
                    method=args.method,
                    configured_compute=configured_compute,
                )
                if args.method == "qacr_tf":
                    batch_meta = getattr(model, "_qacr_tf_batch_meta", None)
                    if isinstance(batch_meta, dict):
                        profiled_samples = int(batch_meta.get("num_samples", len(subgroup_indices)))
                        qacr_tf_extra_totals["realized_anchor_tokens"] += float(batch_meta.get("realized_anchor_tokens", 0.0)) * profiled_samples
                        qacr_tf_extra_totals["realized_contextual_tokens"] += float(batch_meta.get("realized_contextual_tokens", 0.0)) * profiled_samples
                        qacr_tf_extra_totals["realized_rescue_tokens"] += float(batch_meta.get("realized_rescue_tokens", 0.0)) * profiled_samples
                        qacr_tf_extra_totals["realized_layout_tokens"] += float(batch_meta.get("realized_layout_tokens", 0.0)) * profiled_samples
                        qacr_tf_extra_totals["num_samples"] += profiled_samples
                if missing_prune:
                    no_prune_batches += 1
                total_compute += subgroup_compute * len(subgroup_indices)

                generated_ids = outputs[:, sub_input_ids.shape[1]:]  # skip prompt tokens
                subgroup_pred_strs = processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                for local_idx, sample_idx in enumerate(subgroup_indices):
                    pred_strs[sample_idx] = subgroup_pred_strs[local_idx]

                if batch_selection_traces is not None:
                    subgroup_trace = getattr(model, "_sota_last_trace", None)
                    if subgroup_trace is not None:
                        for local_idx, sample_idx in enumerate(subgroup_indices):
                            if local_idx < len(subgroup_trace):
                                batch_selection_traces[sample_idx] = subgroup_trace[local_idx]

            if any(pred_str is None for pred_str in pred_strs):
                missing_indices = [idx for idx, pred_str in enumerate(pred_strs) if pred_str is None]
                raise RuntimeError(f"Missing decoded outputs for sample indices {missing_indices}")

            for sample_idx, (pred_str, gt_str, gt_list, question, ocr_tokens, sample_id, question_type, metadata, options, image_sizes, preview_image) in enumerate(zip(
                pred_strs,
                gt_answers,
                gt_answer_lists,
                questions,
                ocr_tokens_batch,
                sample_ids,
                question_types,
                metadata_batch,
                options_batch,
                image_sizes_batch,
                preview_images_batch,
            )):
                clean_pred = postprocess_generation(
                    pred_str,
                    question=question,
                    dataset_name=args.dataset,
                    ocr_tokens=ocr_tokens,
                    question_type=question_type,
                    options=options,
                    official_eval=args.official_eval,
                )
                acc = compute_vqa_accuracy(
                    clean_pred,
                    gt_list,
                    dataset_name=args.dataset,
                    question_type=question_type,
                    options=options,
                    official_eval=args.official_eval,
                )
                raw_acc = compute_vqa_accuracy(
                    pred_str,
                    gt_list,
                    dataset_name=args.dataset,
                    question_type=question_type,
                    options=options,
                    official_eval=args.official_eval,
                )
                total_acc += acc
                total_raw_acc += raw_acc
                total_samples += 1

                selection_trace_file = None
                image_preview_file = None
                if selection_dump_dir:
                    under_limit = selection_dump_limit <= 0 or selection_dump_count < selection_dump_limit
                    sample_trace = None if batch_selection_traces is None else batch_selection_traces[sample_idx]
                    if under_limit and sample_trace is not None:
                        preview_name = f"{args.dataset}_{sample_id}_{selection_dump_count:04d}_preview.png"
                        preview_path = Path(selection_dump_dir) / preview_name
                        image_preview_file = _save_preview_image(preview_image, preview_path)
                        trace_payload = {
                            "dataset": args.dataset,
                            "method": args.method,
                            "sample_id": sample_id,
                            "question": question,
                            "question_type": question_type,
                            "gt": gt_str,
                            "gt_answers": gt_list,
                            "pred": clean_pred,
                            "pred_raw": pred_str,
                            "acc": acc,
                            "raw_acc": raw_acc,
                            "image_sizes": _normalize_image_size(image_sizes[0] if isinstance(image_sizes, list) and image_sizes else image_sizes),
                            "image_preview_file": image_preview_file,
                            "ocr_tokens": ocr_tokens,
                            "metadata": metadata,
                            "options": options,
                            "resolved_qacr_tf": resolved_qacr_tf,
                            "resolved_qacr_tf_layer": resolved_qacr_tf_layer,
                            "benchmark_protocol": benchmark_protocol,
                            "trace": _serialize_trace_value(sample_trace),
                        }
                        trace_name = f"{args.dataset}_{sample_id}_{selection_dump_count:04d}.json"
                        trace_path = Path(selection_dump_dir) / trace_name
                        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                        selection_trace_file = str(trace_path)
                        selection_dump_count += 1

                item = {
                    "sample_id": sample_id,
                    "question": question,
                    "question_type": question_type,
                    "gt": gt_str,
                    "gt_answers": gt_list,
                    "pred_raw": pred_str,
                    "pred": clean_pred,
                    "acc": acc,
                    "raw_acc": raw_acc,
                    **({"metadata": metadata} if metadata else {}),
                    **({"options": options} if options else {}),
                    **({"image_sizes": image_sizes} if image_sizes else {}),
                    **({"image_preview_file": image_preview_file} if image_preview_file else {}),
                    **({"selection_trace_file": selection_trace_file} if selection_trace_file else {}),
                }
                results.append(item)

    metrics = {
        "accuracy": total_acc / total_samples,
        "raw_accuracy": total_raw_acc / total_samples,
        "mean_compute": total_compute / total_samples,
        "total_evaluated": total_samples,
    }
    if uses_safe_external_grouping and safe_group_stats["groups_total"] > 0:
        metrics.update(
            safe_generate_groups_total=safe_group_stats["groups_total"],
            safe_singleton_groups_total=safe_group_stats["singleton_groups_total"],
            safe_multi_sample_groups_total=safe_group_stats["multi_sample_groups_total"],
            safe_grouped_samples_total=safe_group_stats["samples_grouped_total"],
            safe_singleton_samples_total=safe_group_stats["samples_singleton_total"],
            safe_mean_group_size=(total_samples / safe_group_stats["groups_total"]),
            safe_max_group_size=safe_group_stats["max_group_size"],
        )
    if runtime_state is not None:
        metrics.update(_summarize_runtime_metrics(runtime_state))
    metrics.update(summarize_dataset_metrics(results, args.dataset))
    if args.method == "qacr_tf" and qacr_tf_extra_totals["num_samples"] > 0:
        metrics.update(
            realized_anchor_tokens=qacr_tf_extra_totals["realized_anchor_tokens"] / qacr_tf_extra_totals["num_samples"],
            realized_contextual_tokens=qacr_tf_extra_totals["realized_contextual_tokens"] / qacr_tf_extra_totals["num_samples"],
            realized_rescue_tokens=qacr_tf_extra_totals["realized_rescue_tokens"] / qacr_tf_extra_totals["num_samples"],
            realized_layout_tokens=qacr_tf_extra_totals["realized_layout_tokens"] / qacr_tf_extra_totals["num_samples"],
        )
    if args.method != "original" and no_prune_batches > 0:
        logger.warning(
            "Pruning did not trigger in %d/%d batches; those batches were counted as full compute.",
            no_prune_batches,
            max(eval_units_total, 1),
        )
    logger.info("\n========== Benchmark Results ==========\n" + \
                "\n".join(f"{k}: {_format_metric_value(v)}" for k, v in metrics.items()) + \
                "\n=======================================")

    suffix = ""
    if args.num_shards > 1:
        suffix = f"_shard{args.shard_id}of{args.num_shards}"
    out_file = Path(args.out_file) if args.out_file else Path(args.out_dir) / f"{args.method}_{args.dataset}{suffix}_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": metrics,
        "args": vars(args),
        "resolved_generation": resolved_generation,
        "benchmark_protocol": benchmark_protocol,
        "results": results,
    }
    if args.method == "qacr_tf":
        payload["resolved_qacr_tf"] = resolved_qacr_tf
        payload["resolved_qacr_tf_layer"] = resolved_qacr_tf_layer
        payload["qacr_tf_run_metadata"] = {
            "model_scale_bucket": None if resolved_qacr_tf is None else resolved_qacr_tf.get("model_scale_bucket"),
            "layer_ratio_applied": None if resolved_qacr_tf_layer is None else resolved_qacr_tf_layer.get("layer_ratio_applied"),
            "realized_anchor_tokens": metrics.get("realized_anchor_tokens"),
            "realized_contextual_tokens": metrics.get("realized_contextual_tokens"),
            "realized_rescue_tokens": metrics.get("realized_rescue_tokens"),
            "realized_layout_tokens": metrics.get("realized_layout_tokens"),
        }
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved detailed results to %s", out_file)


if __name__ == "__main__":
    main()
