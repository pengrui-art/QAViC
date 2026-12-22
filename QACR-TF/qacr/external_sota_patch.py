"""Monkey patches for training-free SOTA evaluation on Qwen3.5-VL.

This module wraps the Qwen3.5 language model to dynamically prune visual tokens
in the LLM after a few layers, or compresses visual tokens before the LLM.
"""

import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast


def _find_visual_tokens(inputs_embeds, model_config):
    """
    Heuristically find visual tokens by inspecting inputs_embeds or config.
    In Qwen2-VL, vision tokens are typically inserted in large contiguous blocks.
    To be safe and training-free, we identify PRUNABLE tokens as any tokens except the first N
    and the last M (where the user question in VQA usually lies).
    """
    seq_len = inputs_embeds.shape[1]
    can_prune_mask = torch.zeros(seq_len, dtype=torch.bool, device=inputs_embeds.device)
    # Protect up to 16 prefix and 96 suffix positions, capped at a quarter each.
    # In VQA, visual tokens are in the middle.
    protect_start = min(16, seq_len // 4)
    protect_end = min(96, seq_len // 4)
    if seq_len > protect_start + protect_end:
        can_prune_mask[protect_start:-protect_end] = True
    return can_prune_mask


def _gather_sequence(hidden_states, keep_indices):
    return torch.gather(
        hidden_states,
        1,
        keep_indices.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1]),
    )


def _gather_position_ids(position_ids, keep_indices):
    if position_ids is None:
        return position_ids
    if position_ids.ndim == 3:
        pos_keep = keep_indices.unsqueeze(0).expand(position_ids.shape[0], -1, -1)
        return torch.gather(position_ids, 2, pos_keep)
    if position_ids.ndim == 2:
        return torch.gather(position_ids, 1, keep_indices)
    return position_ids


def _gather_position_embeddings(position_embeddings, keep_indices):
    if position_embeddings is None:
        return position_embeddings
    cos, sin = position_embeddings
    cos = torch.gather(cos, 1, keep_indices.unsqueeze(-1).expand(-1, -1, cos.shape[-1]))
    sin = torch.gather(sin, 1, keep_indices.unsqueeze(-1).expand(-1, -1, sin.shape[-1]))
    return cos, sin


def _gather_attention_mask(attention_mask, keep_indices):
    if attention_mask is None:
        return attention_mask
    if isinstance(attention_mask, dict):
        return {k: _gather_attention_mask(v, keep_indices) for k, v in attention_mask.items()}
    if not hasattr(attention_mask, "shape"):
        return attention_mask
    if attention_mask.ndim == 2:
        return torch.gather(attention_mask, 1, keep_indices)
    if attention_mask.ndim == 4:
        gathered = torch.gather(
            attention_mask,
            2,
            keep_indices.unsqueeze(1).unsqueeze(-1).expand(-1, attention_mask.shape[1], -1, attention_mask.shape[-1]),
        )
        gathered = torch.gather(
            gathered,
            3,
            keep_indices.unsqueeze(1).unsqueeze(2).expand(-1, gathered.shape[1], gathered.shape[2], -1),
        )
        return gathered
    return attention_mask


def _gather_token_ids(token_ids, keep_indices):
    if token_ids is None:
        return token_ids
    if token_ids.ndim == 2:
        return torch.gather(token_ids, 1, keep_indices)
    return token_ids


def _gather_bool_mask(mask, keep_indices):
    if mask is None:
        return mask
    if mask.ndim == 2:
        return torch.gather(mask, 1, keep_indices)
    if mask.ndim == 1:
        return torch.gather(mask.unsqueeze(0), 1, keep_indices).squeeze(0)
    return mask


def _full_keep_valid_mask(keep_indices: torch.Tensor | None, keep_valid_mask: torch.Tensor | None) -> torch.Tensor | None:
    if keep_indices is None:
        return keep_valid_mask
    if keep_valid_mask is None:
        return torch.ones_like(keep_indices, dtype=torch.bool)
    return keep_valid_mask


def _build_left_padded_keep_indices(
    keep_indices_list: list[torch.Tensor],
    *,
    pad_value: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not keep_indices_list:
        raise ValueError("keep_indices_list must not be empty")
    device = keep_indices_list[0].device
    dtype = keep_indices_list[0].dtype
    batch_size = len(keep_indices_list)
    target_len = max(int(indices.numel()) for indices in keep_indices_list)
    keep_indices = torch.full((batch_size, target_len), int(pad_value), dtype=dtype, device=device)
    keep_valid_mask = torch.zeros((batch_size, target_len), dtype=torch.bool, device=device)
    for batch_idx, indices in enumerate(keep_indices_list):
        current_len = int(indices.numel())
        if current_len <= 0:
            continue
        keep_indices[batch_idx, -current_len:] = indices
        keep_valid_mask[batch_idx, -current_len:] = True
    return keep_indices, keep_valid_mask


def _gather_sequence_with_padding(hidden_states, keep_indices, keep_valid_mask=None):
    gathered = _gather_sequence(hidden_states, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if keep_valid_mask is not None:
        gathered = gathered.masked_fill(~keep_valid_mask.unsqueeze(-1), 0)
    return gathered


def _gather_position_ids_with_padding(position_ids, keep_indices, keep_valid_mask=None):
    gathered = _gather_position_ids(position_ids, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if gathered is None or keep_valid_mask is None:
        return gathered
    if gathered.ndim == 3:
        return gathered.masked_fill(~keep_valid_mask.unsqueeze(0), 0)
    if gathered.ndim == 2:
        return gathered.masked_fill(~keep_valid_mask, 0)
    return gathered


def _gather_position_embeddings_with_padding(position_embeddings, keep_indices, keep_valid_mask=None):
    gathered = _gather_position_embeddings(position_embeddings, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if gathered is None or keep_valid_mask is None:
        return gathered
    cos, sin = gathered
    invalid = ~keep_valid_mask.unsqueeze(-1)
    cos = cos.masked_fill(invalid, 0)
    sin = sin.masked_fill(invalid, 0)
    return cos, sin


def _gather_token_ids_with_padding(token_ids, keep_indices, keep_valid_mask=None):
    gathered = _gather_token_ids(token_ids, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if gathered is None or keep_valid_mask is None:
        return gathered
    if gathered.ndim == 2:
        return gathered.masked_fill(~keep_valid_mask, 0)
    return gathered


def _gather_bool_mask_with_padding(mask, keep_indices, keep_valid_mask=None):
    gathered = _gather_bool_mask(mask, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if gathered is None or keep_valid_mask is None:
        return gathered
    if gathered.ndim == 2:
        return gathered & keep_valid_mask
    if gathered.ndim == 1:
        return gathered & keep_valid_mask[0]
    return gathered


def _gather_attention_mask_with_padding(attention_mask, keep_indices, keep_valid_mask=None):
    gathered = _gather_attention_mask(attention_mask, keep_indices)
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if gathered is None or keep_valid_mask is None:
        return gathered
    if isinstance(gathered, dict):
        return {key: _gather_attention_mask_with_padding(value, keep_indices, keep_valid_mask) for key, value in gathered.items()}
    if not hasattr(gathered, "shape"):
        return gathered
    if gathered.ndim == 2:
        return gathered.masked_fill(~keep_valid_mask, 0)
    if gathered.ndim == 4:
        if torch.is_floating_point(gathered):
            fill_value = torch.finfo(gathered.dtype).min
        else:
            fill_value = 0
        gathered = gathered.masked_fill(~keep_valid_mask[:, None, None, :], fill_value)
        return gathered
    return gathered


def _as_batch_long_offsets(offsets, batch_size: int, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(offsets):
        offset_tensor = offsets.to(device=device, dtype=torch.long)
    else:
        offset_tensor = torch.full((batch_size, 1), int(offsets), dtype=torch.long, device=device)
    if offset_tensor.ndim == 0:
        offset_tensor = offset_tensor.view(1, 1).expand(batch_size, 1)
    elif offset_tensor.ndim == 1:
        offset_tensor = offset_tensor.view(-1, 1)
    if offset_tensor.shape[0] != batch_size:
        if offset_tensor.shape[0] == 1:
            offset_tensor = offset_tensor.expand(batch_size, -1)
        else:
            raise ValueError(f"Expected batch_size={batch_size} offsets, got {tuple(offset_tensor.shape)}")
    return offset_tensor


def _offset_position_ids(position_ids, offsets):
    if position_ids is None:
        return position_ids
    if position_ids.ndim == 3:
        offset_tensor = _as_batch_long_offsets(offsets, position_ids.shape[1], position_ids.device)
        return position_ids + offset_tensor.unsqueeze(0)
    if position_ids.ndim == 2:
        offset_tensor = _as_batch_long_offsets(offsets, position_ids.shape[0], position_ids.device)
        return position_ids + offset_tensor
    return position_ids


def _compute_decode_position_ids(
    attention_mask,
    *,
    current_len: int,
    rope_deltas=None,
    cache_length_offset=0,
):
    if attention_mask is None or getattr(attention_mask, "ndim", None) != 2:
        return None
    text_position_ids = attention_mask.long().cumsum(-1) - 1
    text_position_ids = text_position_ids.masked_fill(attention_mask == 0, 0)
    position_ids = text_position_ids[:, -int(current_len):]
    if rope_deltas is not None:
        if not torch.is_tensor(rope_deltas):
            rope_deltas = torch.tensor(rope_deltas, device=position_ids.device, dtype=position_ids.dtype)
        rope_deltas = rope_deltas.to(device=position_ids.device, dtype=position_ids.dtype)
        if rope_deltas.ndim == 1:
            rope_deltas = rope_deltas.view(-1, 1)
        position_ids = position_ids + rope_deltas
    return _offset_position_ids(position_ids, cache_length_offset)


def _build_decode_keep_indices(
    keep_indices: torch.Tensor,
    current_attention_length: int,
    suffix_length: int,
    keep_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep_valid_mask = _full_keep_valid_mask(keep_indices, keep_valid_mask)
    if suffix_length <= 0:
        return keep_indices, keep_valid_mask
    suffix = torch.arange(
        current_attention_length - suffix_length,
        current_attention_length,
        device=keep_indices.device,
        dtype=keep_indices.dtype,
    ).unsqueeze(0).expand(keep_indices.shape[0], -1)
    suffix_valid = torch.ones((keep_indices.shape[0], suffix_length), dtype=torch.bool, device=keep_indices.device)
    return (
        torch.cat([keep_indices, suffix], dim=1),
        torch.cat([keep_valid_mask, suffix_valid], dim=1),
    )


def _compute_valid_lengths(attention_mask, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    if attention_mask is not None and getattr(attention_mask, "ndim", None) == 2:
        return attention_mask.to(device=device, dtype=torch.long).sum(dim=1)
    return torch.full((batch_size,), int(seq_len), dtype=torch.long, device=device)


def _group_image_embeds_by_sample(
    input_ids: torch.Tensor,
    image_embeds: tuple[torch.Tensor, ...] | list[torch.Tensor],
    image_token_id: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    image_positions_per_sample: list[torch.Tensor] = []
    image_embeds_per_sample: list[torch.Tensor] = []
    image_cursor = 0
    for batch_idx in range(input_ids.shape[0]):
        image_positions = torch.where(input_ids[batch_idx] == image_token_id)[0]
        expected_tokens = int(image_positions.numel())
        collected_chunks = []
        collected_tokens = 0
        while collected_tokens < expected_tokens and image_cursor < len(image_embeds):
            chunk = image_embeds[image_cursor].to(device=device, dtype=dtype)
            collected_chunks.append(chunk)
            collected_tokens += int(chunk.shape[0])
            image_cursor += 1
        if collected_tokens != expected_tokens:
            raise ValueError(
                "Image features and image placeholders are out of sync for batched pruning: "
                f"sample={batch_idx}, expected_tokens={expected_tokens}, collected_tokens={collected_tokens}."
            )
        if collected_chunks:
            sample_embeds = torch.cat(collected_chunks, dim=0)
        else:
            sample_embeds = torch.zeros((0, hidden_size), device=device, dtype=dtype)
        image_positions_per_sample.append(image_positions)
        image_embeds_per_sample.append(sample_embeds)
    if image_cursor != len(image_embeds):
        raise ValueError(
            "Unused image feature chunks remained after sample grouping: "
            f"used={image_cursor}, total={len(image_embeds)}."
        )
    return image_positions_per_sample, image_embeds_per_sample


def _normalize_per_sample(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    x_min = x.min(dim=1, keepdim=True).values
    x_max = x.max(dim=1, keepdim=True).values
    return (x - x_min) / (x_max - x_min + eps)


def _make_selection_trace(
    *,
    method_name: str,
    layer_idx: int,
    seq_len: int,
    keep_ratio: float | None,
    candidate_positions: torch.Tensor,
    can_prune_mask: torch.Tensor,
    keep_indices: torch.Tensor,
    drop_positions: torch.Tensor,
    combined_scores: torch.Tensor | None = None,
    extra: dict | None = None,
) -> dict:
    trace = {
        "method_name": str(method_name),
        "layer_idx": int(layer_idx),
        "seq_len": int(seq_len),
        "keep_ratio": None if keep_ratio is None else float(keep_ratio),
        "candidate_positions": candidate_positions.detach().cpu(),
        "can_prune_mask": can_prune_mask.detach().cpu(),
        "keep_indices": keep_indices.detach().cpu(),
        "drop_positions": drop_positions.detach().cpu(),
    }
    if combined_scores is not None:
        trace["combined_scores"] = combined_scores.detach().cpu()
    if extra:
        for key, value in extra.items():
            if isinstance(value, torch.Tensor):
                trace[key] = value.detach().cpu()
            else:
                trace[key] = value
    return trace


def _store_selection_traces(model: nn.Module, method_name: str, traces: list[dict]) -> None:
    model._sota_last_trace = traces
    if method_name == "qacr_tf":
        model._qacr_tf_last_trace = traces


def _safe_topk_count(num_items: int, ratio: float, *, minimum: int = 0, maximum: int | None = None) -> int:
    if num_items <= 0:
        return 0
    target = int(round(float(num_items) * float(ratio)))
    target = max(int(minimum), target)
    if maximum is not None:
        target = min(target, int(maximum))
    return min(target, int(num_items))


def _topk_overlap_ratio(
    scores_a: torch.Tensor,
    scores_b: torch.Tensor,
    *,
    topk: int,
) -> torch.Tensor:
    if scores_a.ndim != 2 or scores_b.ndim != 2:
        raise ValueError("scores_a and scores_b must be rank-2 tensors")
    num_items = int(scores_a.shape[1])
    if num_items <= 0:
        return torch.zeros((scores_a.shape[0], 1), device=scores_a.device, dtype=torch.float32)
    topk = max(1, min(int(topk), num_items))
    order_a = torch.topk(scores_a, topk, dim=1, largest=True).indices
    order_b = torch.topk(scores_b, topk, dim=1, largest=True).indices
    matches = (order_a.unsqueeze(-1) == order_b.unsqueeze(1)).any(dim=-1).float()
    return matches.mean(dim=1, keepdim=True)


def _compute_qacr_tf_query_gate(
    raw_attn: torch.Tensor,
    raw_query: torch.Tensor,
    query_norm: torch.Tensor,
    *,
    gate_mode: str,
) -> dict:
    batch_size, num_items = raw_query.shape
    zeros = torch.zeros((batch_size, 1), device=raw_query.device, dtype=torch.float32)
    if num_items <= 0 or gate_mode == "off":
        return {
            "gate": None,
            "focus": zeros,
            "agreement": zeros,
            "concentration": zeros,
            "conflict": zeros,
            "mode": "off",
        }

    topk = max(1, min(num_items, 8))
    attn_std = raw_attn.std(dim=1, keepdim=True, unbiased=False)
    query_std = raw_query.std(dim=1, keepdim=True, unbiased=False)
    focus = query_std / (query_std + attn_std + 1e-6)
    agreement = _topk_overlap_ratio(raw_attn, raw_query, topk=topk)
    concentration = torch.topk(query_norm, topk, dim=1, largest=True).values.mean(dim=1, keepdim=True)
    conflict = (1.0 - agreement).clamp(0.0, 1.0)

    mode = str(gate_mode or "off").strip().lower()
    if mode == "v1":
        gate = 0.50 + 0.50 * focus
    elif mode == "v2":
        gate = 0.15 + 0.45 * focus + 0.25 * agreement + 0.30 * concentration - 0.20 * conflict
        gate = gate.clamp(0.20, 1.15)
    else:
        raise ValueError(f"Unsupported qacr_tf query gate mode: {gate_mode!r}")

    return {
        "gate": gate,
        "focus": focus,
        "agreement": agreement,
        "concentration": concentration,
        "conflict": conflict,
        "mode": mode,
    }


def _resolve_qacr_tf_score_weights(
    score_mode: str,
    attn_weight: float,
    query_weight: float,
    energy_weight: float,
) -> tuple[float, float, float, str]:
    """Resolve component weights for a named QACR-TF ablation mode."""
    mode = str(score_mode or "full").strip().lower()
    aliases = {
        "default": "full",
        "attn": "attn_only",
        "query": "query_only",
        "energy": "energy_only",
        "no_query": "attn_energy",
        "no_attn": "query_energy",
        "no_energy": "attn_query",
        "adaptive_no_energy": "adaptive_attn_query",
        "adaptive_no_energy_v2": "adaptive_attn_query_v2",
    }
    mode = aliases.get(mode, mode)

    if mode == "full":
        return float(attn_weight), float(query_weight), float(energy_weight), "off"
    if mode == "attn_only":
        return 1.0, 0.0, 0.0, "off"
    if mode == "query_only":
        return 0.0, 1.0, 0.0, "off"
    if mode == "energy_only":
        return 0.0, 0.0, 1.0, "off"
    if mode == "attn_query":
        return float(attn_weight), float(query_weight), 0.0, "off"
    if mode == "adaptive_attn_query":
        return float(attn_weight), float(query_weight), 0.0, "v1"
    if mode == "adaptive_attn_query_v2":
        return float(attn_weight), float(query_weight), 0.0, "v2"
    if mode == "attn_energy":
        return float(attn_weight), 0.0, float(energy_weight), "off"
    if mode == "query_energy":
        return 0.0, float(query_weight), float(energy_weight), "off"
    if mode == "random":
        return 0.0, 0.0, 0.0, "off"
    raise ValueError(
        "Unsupported qacr_tf score_mode="
        f"{score_mode!r}. Choose from full, attn_only, query_only, energy_only, "
        "attn_query, adaptive_attn_query, adaptive_attn_query_v2, attn_energy, query_energy, "
        "no_query, no_attn, no_energy, adaptive_no_energy, adaptive_no_energy_v2, random."
    )


def _qacr_tf_candidate_scores(
    hidden_states: torch.Tensor,
    attn_scores: torch.Tensor,
    can_prune_mask: torch.Tensor,
    query_tail_tokens: int = 64,
    attn_weight: float = 0.55,
    query_weight: float = 0.30,
    energy_weight: float = 0.15,
    score_mode: str = "full",
    query_gate_mode: str = "auto",
) -> torch.Tensor:
    """Query-aware training-free token scoring for QACR-TF."""
    return _qacr_tf_score_details(
        hidden_states=hidden_states,
        attn_scores=attn_scores,
        can_prune_mask=can_prune_mask,
        query_tail_tokens=query_tail_tokens,
        attn_weight=attn_weight,
        query_weight=query_weight,
        energy_weight=energy_weight,
        score_mode=score_mode,
        query_gate_mode=query_gate_mode,
    )["combined"]


def _qacr_tf_score_details(
    hidden_states: torch.Tensor,
    attn_scores: torch.Tensor,
    can_prune_mask: torch.Tensor,
    query_tail_tokens: int = 64,
    attn_weight: float = 0.55,
    query_weight: float = 0.30,
    energy_weight: float = 0.15,
    score_mode: str = "full",
    query_gate_mode: str = "auto",
) -> dict:
    """Return combined QACR-TF scores together with per-component details."""
    num_candidates = int(can_prune_mask.sum().item())
    if num_candidates == 0:
        empty = attn_scores[:, :0]
        return {
            "combined": empty,
            "attn_raw": empty,
            "query_raw": empty,
            "energy_raw": empty,
            "attn_norm": empty,
            "query_norm": empty,
            "energy_norm": empty,
            "query_gate": None,
            "query_reliability_gate": None,
            "query_focus": None,
            "query_alignment": None,
            "query_concentration": None,
            "query_conflict": None,
            "query_gate_mode": "off",
            "resolved_attn_weight": 0.0,
            "resolved_query_weight": 0.0,
            "resolved_energy_weight": 0.0,
            "candidate_positions": torch.where(can_prune_mask)[0],
            "tail": 0,
        }

    seq_len = hidden_states.shape[1]
    tail = max(1, min(int(query_tail_tokens), seq_len))
    tail_states = hidden_states[:, -tail:, :].float()
    query_anchor = F.normalize(tail_states.mean(dim=1), dim=-1)

    token_states = F.normalize(hidden_states.float(), dim=-1)
    query_sim = torch.einsum("bsd,bd->bs", token_states, query_anchor)
    token_energy = hidden_states.float().norm(dim=-1)

    attn_c = _normalize_per_sample(attn_scores[:, can_prune_mask])
    query_c = _normalize_per_sample(query_sim[:, can_prune_mask])
    energy_c = _normalize_per_sample(token_energy[:, can_prune_mask])

    resolved_attn, resolved_query, resolved_energy, implied_gate_mode = _resolve_qacr_tf_score_weights(
        score_mode=score_mode,
        attn_weight=attn_weight,
        query_weight=query_weight,
        energy_weight=energy_weight,
    )
    if str(score_mode or "full").strip().lower() == "random":
        combined = torch.rand_like(attn_c, dtype=torch.float32)
        return {
            "combined": combined,
            "attn_raw": attn_scores[:, can_prune_mask].float(),
            "query_raw": query_sim[:, can_prune_mask].float(),
            "energy_raw": token_energy[:, can_prune_mask].float(),
            "attn_norm": attn_c,
            "query_norm": query_c,
            "energy_norm": energy_c,
            "query_gate": None,
            "query_reliability_gate": None,
            "query_focus": None,
            "query_alignment": None,
            "query_concentration": None,
            "query_conflict": None,
            "query_gate_mode": "off",
            "resolved_attn_weight": 0.0,
            "resolved_query_weight": 0.0,
            "resolved_energy_weight": 0.0,
            "candidate_positions": torch.where(can_prune_mask)[0],
            "tail": tail,
        }

    weight_sum = float(resolved_attn + resolved_query + resolved_energy)
    if weight_sum <= 0:
        resolved_attn, resolved_query, resolved_energy = 0.55, 0.30, 0.15
        weight_sum = 1.0

    raw_attn = attn_scores[:, can_prune_mask].float()
    raw_query = query_sim[:, can_prune_mask].float()
    if str(query_gate_mode or "auto").strip().lower() == "auto":
        gate_mode = implied_gate_mode
    else:
        gate_mode = str(query_gate_mode).strip().lower()
    gate_stats = _compute_qacr_tf_query_gate(
        raw_attn=raw_attn,
        raw_query=raw_query,
        query_norm=query_c,
        gate_mode=gate_mode if resolved_query > 0.0 else "off",
    )
    query_gate = gate_stats["gate"]

    resolved_attn /= weight_sum
    resolved_query /= weight_sum
    resolved_energy /= weight_sum

    combined_query = query_c if query_gate is None else query_c * query_gate

    combined = (
        resolved_attn * attn_c
        + resolved_query * combined_query
        + resolved_energy * energy_c
    )
    return {
        "combined": combined,
        "attn_raw": attn_scores[:, can_prune_mask].float(),
        "query_raw": query_sim[:, can_prune_mask].float(),
        "energy_raw": token_energy[:, can_prune_mask].float(),
        "attn_norm": attn_c,
        "query_norm": query_c,
        "energy_norm": energy_c,
        "query_gate": query_gate,
        "query_reliability_gate": query_gate,
        "query_focus": gate_stats["focus"],
        "query_alignment": gate_stats["agreement"],
        "query_concentration": gate_stats["concentration"],
        "query_conflict": gate_stats["conflict"],
        "query_gate_mode": gate_stats["mode"],
        "resolved_attn_weight": float(resolved_attn),
        "resolved_query_weight": float(resolved_query),
        "resolved_energy_weight": float(resolved_energy),
        "candidate_positions": torch.where(can_prune_mask)[0],
        "tail": tail,
    }


def _qacr_tf_should_enable_coverage_rescue(dataset_name: str) -> bool:
    dataset_key = str(dataset_name or "").strip().lower()
    return dataset_key in {"docvqa", "textvqa", "chartqa"}


def _qacr_tf_layout_coordinates(
    candidate_positions: torch.Tensor,
    *,
    layout_merge_mode: str,
) -> torch.Tensor | None:
    mode = str(layout_merge_mode or "off").strip().lower()
    if mode in {"", "off", "none"} or candidate_positions.numel() <= 1:
        return None

    num_candidates = int(candidate_positions.numel())
    device = candidate_positions.device
    dtype = torch.float32

    if mode == "sequence":
        denom = max(float(num_candidates - 1), 1.0)
        coord = torch.arange(num_candidates, device=device, dtype=dtype) / denom
        return coord.unsqueeze(1)

    if mode == "grid_auto":
        width = max(1, int(round(num_candidates ** 0.5)))
        linear = torch.arange(num_candidates, device=device, dtype=dtype)
        x = torch.remainder(linear, width)
        y = torch.div(linear, width, rounding_mode="floor")
        x = x / max(float(width - 1), 1.0)
        y = y / max(float(torch.max(y).item()), 1.0)
        return torch.stack([x, y], dim=1)

    return None


def _qacr_tf_pick_layout_coverage_indices(
    candidate_positions: torch.Tensor,
    combined_scores: torch.Tensor,
    query_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    *,
    layout_num: int,
) -> torch.Tensor:
    if layout_num <= 0:
        return candidate_positions[:0]

    num_candidates = int(candidate_positions.numel())
    if num_candidates <= 0:
        return candidate_positions[:0]

    coverage_scores = combined_scores.float() + 0.25 * query_scores.float()
    picked = []
    bins = max(1, min(int(layout_num), num_candidates))
    for bin_id in range(bins):
        start = int(round(bin_id * num_candidates / bins))
        end = int(round((bin_id + 1) * num_candidates / bins))
        if end <= start:
            continue
        local_indices = torch.arange(start, end, device=candidate_positions.device, dtype=torch.long)
        local_indices = local_indices[~selected_mask[local_indices]]
        if local_indices.numel() == 0:
            continue
        best_local = local_indices[torch.argmax(coverage_scores[local_indices])]
        picked.append(best_local)
        selected_mask[best_local] = True
        if len(picked) >= layout_num:
            break

    if len(picked) < layout_num:
        fallback_scores = coverage_scores.clone()
        fallback_scores[selected_mask] = -float("inf")
        fallback = torch.argsort(fallback_scores, descending=True)[: layout_num - len(picked)]
        for idx in fallback:
            if torch.isfinite(fallback_scores[idx]):
                picked.append(idx)
                selected_mask[idx] = True

    if not picked:
        return candidate_positions[:0]
    return torch.stack(picked).to(dtype=torch.long, device=candidate_positions.device)


def _qacr_tf_merge_sample(
    candidate_states: torch.Tensor,
    candidate_positions: torch.Tensor,
    combined_scores: torch.Tensor,
    query_scores: torch.Tensor,
    *,
    total_keep: int,
    anchor_ratio: float,
    contextual_ratio: float,
    coverage_rescue_ratio: float,
    allow_coverage_rescue: bool,
    layout_merge_mode: str = "off",
    layout_merge_weight: float = 0.0,
    layout_coverage_ratio: float = 0.0,
) -> dict:
    num_candidates = int(candidate_positions.numel())
    empty_positions = candidate_positions[:0]
    empty_assignments = torch.empty((0, 2), dtype=torch.long, device=candidate_positions.device)
    if num_candidates <= 0 or total_keep <= 0:
        return {
            "selected_positions": empty_positions,
            "selected_embeds": candidate_states[:0],
            "selected_mask": torch.zeros(num_candidates, dtype=torch.bool, device=candidate_positions.device),
            "anchor_positions": empty_positions,
            "contextual_positions": empty_positions,
            "coverage_rescue_positions": empty_positions,
            "layout_coverage_positions": empty_positions,
            "merge_assignment": empty_assignments,
            "merge_assignment_stats": {
                "num_candidates": int(num_candidates),
                "num_selected": 0,
                "num_anchors": 0,
                "num_contextual": 0,
                "num_rescue": 0,
                "num_layout": 0,
                "num_merged_sources": 0,
            },
        }

    total_keep = max(1, min(int(total_keep), num_candidates))
    if total_keep >= num_candidates:
        return {
            "selected_positions": candidate_positions,
            "selected_embeds": candidate_states,
            "selected_mask": torch.ones(num_candidates, dtype=torch.bool, device=candidate_positions.device),
            "anchor_positions": candidate_positions,
            "contextual_positions": empty_positions,
            "coverage_rescue_positions": empty_positions,
            "layout_coverage_positions": empty_positions,
            "merge_assignment": empty_assignments,
            "merge_assignment_stats": {
                "num_candidates": int(num_candidates),
                "num_selected": int(total_keep),
                "num_anchors": int(total_keep),
                "num_contextual": 0,
                "num_rescue": 0,
                "num_layout": 0,
                "num_merged_sources": 0,
            },
        }

    layout_coords = _qacr_tf_layout_coordinates(
        candidate_positions,
        layout_merge_mode=layout_merge_mode,
    )
    use_layout = layout_coords is not None and float(layout_merge_weight) > 0.0
    layout_num = _safe_topk_count(
        total_keep,
        layout_coverage_ratio if use_layout else 0.0,
        minimum=0,
        maximum=max(total_keep - 1, 0),
    )
    rescue_num = _safe_topk_count(
        total_keep,
        coverage_rescue_ratio if allow_coverage_rescue else 0.0,
        minimum=0,
        maximum=max(total_keep - layout_num - 1, 0),
    )
    remaining_after_rescue = total_keep - rescue_num - layout_num
    anchor_num = _safe_topk_count(
        remaining_after_rescue,
        anchor_ratio,
        minimum=1,
        maximum=max(remaining_after_rescue, 1),
    )
    remaining_after_anchor = total_keep - anchor_num - rescue_num - layout_num
    contextual_num = min(
        max(0, remaining_after_anchor),
        _safe_topk_count(total_keep, contextual_ratio, minimum=0, maximum=max(remaining_after_anchor, 0)),
    )
    anchor_num = total_keep - contextual_num - rescue_num - layout_num

    order_by_score = torch.argsort(combined_scores, descending=True)
    selected_anchor_idx = order_by_score[:anchor_num]
    selected_mask = torch.zeros(num_candidates, dtype=torch.bool, device=candidate_positions.device)
    selected_mask[selected_anchor_idx] = True

    selected_rescue_idx = empty_positions
    if rescue_num > 0:
        query_rescue_scores = query_scores.clone()
        query_rescue_scores[selected_mask] = -float("inf")
        rescue_order = torch.argsort(query_rescue_scores, descending=True)
        selected_rescue_idx = rescue_order[:rescue_num]
        selected_mask[selected_rescue_idx] = True

    selected_layout_idx = empty_positions
    if layout_num > 0:
        selected_layout_idx = _qacr_tf_pick_layout_coverage_indices(
            candidate_positions=candidate_positions,
            combined_scores=combined_scores,
            query_scores=query_scores,
            selected_mask=selected_mask,
            layout_num=layout_num,
        )

    selected_context_idx = empty_positions
    if contextual_num > 0:
        remaining_scores = combined_scores.clone()
        remaining_scores[selected_mask] = -float("inf")
        remaining_order = torch.argsort(remaining_scores, descending=True)
        selected_context_idx = remaining_order[:contextual_num]
        selected_mask[selected_context_idx] = True

    selected_idx = torch.where(selected_mask)[0]
    if selected_idx.numel() < total_keep:
        fallback = torch.where(~selected_mask)[0][: total_keep - int(selected_idx.numel())]
        if fallback.numel() > 0:
            selected_mask[fallback] = True
            selected_idx = torch.where(selected_mask)[0]

    selected_positions = candidate_positions[selected_idx]
    selected_states = candidate_states[selected_idx].clone()
    selected_query = query_scores[selected_idx]

    source_idx = torch.where(~selected_mask)[0]
    merge_assignment = empty_assignments
    if source_idx.numel() > 0 and selected_idx.numel() > 0:
        source_states = candidate_states[source_idx]
        source_query = query_scores[source_idx]
        norm_source = F.normalize(source_states.float(), dim=-1)
        norm_target = F.normalize(selected_states.float(), dim=-1)
        similarity = norm_source @ norm_target.transpose(0, 1)
        query_alignment = 0.50 + 0.50 * (source_query.unsqueeze(1) * selected_query.unsqueeze(0))
        assignment_scores = similarity * query_alignment
        if use_layout:
            source_coords = layout_coords[source_idx]
            target_coords = layout_coords[selected_idx]
            layout_distance = torch.cdist(source_coords, target_coords, p=2)
            layout_affinity = torch.exp(-float(layout_merge_weight) * layout_distance)
            assignment_scores = assignment_scores + float(layout_merge_weight) * layout_affinity
        assignment = assignment_scores.argmax(dim=1)
        assignment_weight = assignment_scores.gather(1, assignment.unsqueeze(1)).squeeze(1).clamp(min=0.0) + 1e-3

        aggregated = torch.zeros_like(selected_states)
        aggregated.index_add_(
            0,
            assignment,
            source_states * assignment_weight.unsqueeze(-1).to(source_states.dtype),
        )
        counts = torch.zeros(
            selected_states.shape[0],
            dtype=assignment_weight.dtype,
            device=assignment_weight.device,
        )
        counts.index_add_(0, assignment, assignment_weight)
        valid = counts > 0
        if torch.any(valid):
            merged_delta = (aggregated[valid] / counts[valid].unsqueeze(-1)).to(selected_states.dtype)
            selected_states[valid] = selected_states[valid] + merged_delta

        merge_assignment = torch.stack(
            [candidate_positions[source_idx], selected_positions[assignment]],
            dim=1,
        )
        merge_assignment = merge_assignment[torch.argsort(merge_assignment[:, 0])]

    selected_order = torch.argsort(selected_positions)
    selected_positions = selected_positions[selected_order]
    selected_states = selected_states[selected_order]

    anchor_positions = torch.sort(candidate_positions[selected_anchor_idx]).values
    rescue_positions = (
        torch.sort(candidate_positions[selected_rescue_idx]).values
        if torch.is_tensor(selected_rescue_idx) and selected_rescue_idx.numel() > 0
        else empty_positions
    )
    contextual_positions = (
        torch.sort(candidate_positions[selected_context_idx]).values
        if torch.is_tensor(selected_context_idx) and selected_context_idx.numel() > 0
        else empty_positions
    )
    layout_positions = (
        torch.sort(candidate_positions[selected_layout_idx]).values
        if torch.is_tensor(selected_layout_idx) and selected_layout_idx.numel() > 0
        else empty_positions
    )

    return {
        "selected_positions": selected_positions,
        "selected_embeds": selected_states,
        "selected_mask": selected_mask,
        "anchor_positions": anchor_positions,
        "contextual_positions": contextual_positions,
        "coverage_rescue_positions": rescue_positions,
        "layout_coverage_positions": layout_positions,
        "merge_assignment": merge_assignment,
        "merge_assignment_stats": {
            "num_candidates": int(num_candidates),
            "num_selected": int(selected_positions.numel()),
            "num_anchors": int(anchor_positions.numel()),
            "num_contextual": int(contextual_positions.numel()),
            "num_rescue": int(rescue_positions.numel()),
            "num_layout": int(layout_positions.numel()),
            "num_merged_sources": int(source_idx.numel()),
            "layout_merge_mode": str(layout_merge_mode),
            "layout_merge_weight": float(layout_merge_weight),
        },
    }


def _visionzip_select_tokens(
    image_embeds: torch.Tensor,
    dominant_keep_ratio: float,
    contextual_keep_ratio: float,
):
    """Select dominant tokens and merge the remaining ones into a few contextual tokens."""
    total_tokens = image_embeds.shape[0]
    if total_tokens <= 1:
        keep_indices = torch.arange(total_tokens, device=image_embeds.device, dtype=torch.long)
        return keep_indices, image_embeds

    dominant_num = max(1, min(total_tokens, int(total_tokens * dominant_keep_ratio)))
    remaining_after_dominant = max(total_tokens - dominant_num, 0)
    contextual_num = 0
    if contextual_keep_ratio > 0.0 and remaining_after_dominant > 0:
        contextual_num = max(1, int(total_tokens * contextual_keep_ratio))
        contextual_num = min(contextual_num, remaining_after_dominant)

    saliency = image_embeds.norm(dim=-1)
    dominant_indices = torch.topk(saliency, dominant_num, largest=True).indices
    dominant_indices = torch.sort(dominant_indices).values

    if contextual_num == 0:
        return dominant_indices, image_embeds[dominant_indices]

    dominant_mask = torch.zeros(total_tokens, dtype=torch.bool, device=image_embeds.device)
    dominant_mask[dominant_indices] = True
    contextual_pool_indices = torch.where(~dominant_mask)[0]
    contextual_pool = image_embeds[contextual_pool_indices]

    if contextual_pool.shape[0] <= contextual_num:
        kept_indices = torch.sort(torch.cat([dominant_indices, contextual_pool_indices], dim=0)).values
        return kept_indices, image_embeds[kept_indices]

    normalized_pool = F.normalize(contextual_pool, dim=-1)
    step = max(1, normalized_pool.shape[0] // contextual_num)
    anchor_pool_indices = torch.arange(0, normalized_pool.shape[0], step, device=image_embeds.device)[:contextual_num]
    anchor_hidden = contextual_pool[anchor_pool_indices]
    anchor_metric = normalized_pool[anchor_pool_indices]

    pool_mask = torch.ones(contextual_pool.shape[0], dtype=torch.bool, device=image_embeds.device)
    pool_mask[anchor_pool_indices] = False
    merge_hidden = contextual_pool[pool_mask]
    merge_metric = normalized_pool[pool_mask]

    aggregated = torch.zeros_like(anchor_hidden)
    if merge_hidden.numel() > 0:
        similarity = merge_metric @ anchor_metric.transpose(0, 1)
        assignment = similarity.argmax(dim=1)
        aggregated.index_add_(0, assignment, merge_hidden)
        counts = torch.bincount(assignment, minlength=contextual_num).clamp(min=1).to(anchor_hidden.dtype)
        aggregated = aggregated / counts.unsqueeze(-1)

    contextual_indices = contextual_pool_indices[anchor_pool_indices]
    contextual_tokens = anchor_hidden + aggregated

    kept_indices = torch.cat([dominant_indices, contextual_indices], dim=0)
    kept_order = torch.argsort(kept_indices)
    kept_indices = kept_indices[kept_order]
    kept_embeds = torch.cat([image_embeds[dominant_indices], contextual_tokens], dim=0)[kept_order]
    return kept_indices, kept_embeds



def _crop_select_tokens(image_embeds: torch.Tensor, image_grid_thw: torch.Tensor, keep_ratio: float):
    # CROP-like proxy: Select tokens forming a spatial region based on ROI center of mass.
    T, H, W = image_grid_thw[0]
    grid_h, grid_w = H // 2, W // 2
    total_tokens = image_embeds.shape[0]
    target_num = max(1, min(total_tokens, int(total_tokens * keep_ratio)))

    if target_num >= total_tokens:
        keep_indices = torch.arange(total_tokens, device=image_embeds.device, dtype=torch.long)
        return keep_indices, image_embeds

    # Compute saliency
    saliency = image_embeds.norm(dim=-1).reshape(T, grid_h, grid_w)

    # Calculate center of mass for first frame
    t = 0
    saliency_t = saliency[t]
    sum_s = saliency_t.sum() + 1e-6
    y_idx = torch.arange(grid_h, device=saliency.device, dtype=torch.float32)
    x_idx = torch.arange(grid_w, device=saliency.device, dtype=torch.float32)
    cy = (saliency_t.sum(dim=1) * y_idx).sum() / sum_s
    cx = (saliency_t.sum(dim=0) * x_idx).sum() / sum_s

    # Spatial distance to the ROI center simulates an expanding bounding box / ellipse
    y_dist = (y_idx.unsqueeze(1) - cy) ** 2
    x_dist = (x_idx.unsqueeze(0) - cx) ** 2
    spatial_dist = y_dist + x_dist # [grid_h, grid_w]

    spatial_dist = spatial_dist.unsqueeze(0).expand(T, -1, -1).reshape(-1)

    # We want the closest tokens (smallest distance)
    keep_indices = torch.topk(-spatial_dist, target_num).indices
    keep_indices = torch.sort(keep_indices).values

    return keep_indices, image_embeds[keep_indices]


def _vispruner_select_tokens(
    image_embeds: torch.Tensor,
    retained_tokens: int,
    important_ratio: float,
):
    """Select important and diverse tokens in a VisPruner-like way."""
    total_tokens = image_embeds.shape[0]
    if total_tokens <= retained_tokens:
        keep_indices = torch.arange(total_tokens, device=image_embeds.device, dtype=torch.long)
        return keep_indices, image_embeds

    important_ratio = float(max(0.0, min(1.0, important_ratio)))
    important_num = max(1, min(retained_tokens, int(round(retained_tokens * important_ratio))))
    diverse_num = max(0, retained_tokens - important_num)

    # Qwen does not expose the exact same CLIP attention path as VisPruner's LLaVA code.
    # We use token saliency from projector-space magnitude as a stable visual cue proxy.
    saliency = image_embeds.norm(dim=-1)
    token_indices = torch.argsort(saliency, descending=True)
    important_indices = token_indices[:important_num]
    residual_indices = token_indices[important_num:]

    if diverse_num <= 0 or residual_indices.numel() == 0:
        important_indices = torch.sort(important_indices).values
        return important_indices, image_embeds[important_indices]

    image_normalized = F.normalize(image_embeds, dim=-1)
    selected_diverse = []
    residual_list = residual_indices.tolist()

    while residual_list and len(selected_diverse) < diverse_num:
        if len(residual_list) == 1:
            selected_diverse.append(residual_list[0])
            break
        half = len(residual_list) // 2
        left = residual_list[:half]
        right = residual_list[half : half * 2]
        if not left or not right:
            selected_diverse.extend(residual_list[: diverse_num - len(selected_diverse)])
            break
        left_tokens = image_normalized[left]
        right_tokens = image_normalized[right]
        scores = left_tokens @ right_tokens.transpose(0, 1)
        similarity = scores.max(dim=-1).values
        keep_order = torch.argsort(similarity, descending=False)
        kept_left = [left[idx] for idx in keep_order.tolist()]
        selected_diverse.extend(kept_left[: max(0, min(diverse_num - len(selected_diverse), len(kept_left)) )])
        residual_list = right + kept_left[len(kept_left) // 2 :]

    if len(selected_diverse) < diverse_num:
        existing = set(selected_diverse)
        for idx in residual_indices.tolist():
            if idx in existing:
                continue
            selected_diverse.append(idx)
            if len(selected_diverse) >= diverse_num:
                break

    selected_indices = torch.cat(
        [
            important_indices,
            torch.tensor(selected_diverse[:diverse_num], device=image_embeds.device, dtype=torch.long),
        ],
        dim=0,
    )
    selected_indices = torch.unique(selected_indices, sorted=True)
    if selected_indices.numel() > retained_tokens:
        selected_indices = selected_indices[:retained_tokens]
    return selected_indices, image_embeds[selected_indices]


def patch_qwen2vl_text_model_forward(
    model: nn.Module,
    prune_layer_indices: list[int],
    keep_ratios: list[float],
    method: str = "fastv",
    method_config: dict | None = None,
):
    """
    Wrap the Qwen3.5 text model for prefill pruning.
    Allows progressive pruning of visual tokens at specified layers.
    """
    assert hasattr(model, "model"), "Expected language model inside the VLM."
    if hasattr(model.model, "language_model"):
        llm = model.model.language_model
    elif hasattr(model, "language_model"):
        llm = model.language_model
    else:
        llm = model.model

    print(f"PATCHING LLM of type: {llm.__class__.__name__}")
    assert hasattr(llm, "layers"), f"Failed to find layers in llm. Found attributes: {dir(llm)}"
    if hasattr(model, "_qacr_sota_patched") and model._qacr_sota_patched:
        # Update config and return
        model._qacr_sota_config = {
            "prune_layers": prune_layer_indices,
            "keep_ratios": keep_ratios,
            "method": method,
            "method_config": method_config or {},
        }
        return

    model._qacr_sota_patched = True
    model._qacr_sota_config = {
        "prune_layers": prune_layer_indices,
        "keep_ratios": keep_ratios,
        "method": method,
        "method_config": method_config or {},
    }
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = None
    model._sota_active_keep_indices = None
    model._sota_active_keep_mask = None
    model._sota_cache_length_offset = 0
    model._qacr_sota_visual_mask = None
    model._sota_last_trace = None
    model._qacr_tf_last_trace = None
    model._qacr_tf_batch_meta = None

    qwen_model = model.model
    orig_qwen_forward = qwen_model.forward

    def qacr_sota_qwen_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if mm_token_type_ids is not None and past_key_values is None:
            model._qacr_sota_visual_mask = (mm_token_type_ids == 1)
        return orig_qwen_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

    qwen_model.forward = types.MethodType(qacr_sota_qwen_forward, qwen_model)

    # The only foolproof way without copying `forward` is wrapping the original layers.
    # We replace each layer with a Wrapper that prunes its OWN inputs if it's the layer AFTER a prune layer!

    for i in range(len(llm.layers)):
        orig_layer = llm.layers[i]

        class PruningWrapper(nn.Module):
            def __init__(self, layer, layer_idx):
                super().__init__()
                self.layer = layer
                self.layer_idx = layer_idx

            def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
                # Check if we need to prune BEFORE running this layer.
                # If layer_idx matches a target prune layer, it means pruning happened at output of layer_idx - 1.
                # Actually, FastV computes attention at layer K, and prunes input to layer K+1.
                config = model._qacr_sota_config

                seq_len = hidden_states.shape[1]

                is_eval_prefill = (seq_len > 1) and not self.training
                active_keep_indices = getattr(model, "_sota_active_keep_indices", None)
                active_keep_mask = _full_keep_valid_mask(
                    active_keep_indices,
                    getattr(model, "_sota_active_keep_mask", None),
                )
                if (
                    is_eval_prefill
                    and active_keep_indices is not None
                    and active_keep_indices.shape[0] == hidden_states.shape[0]
                    and active_keep_indices.shape[1] == seq_len
                ):
                    if position_ids is not None and position_ids.shape[-1] != seq_len:
                        position_ids = _gather_position_ids_with_padding(position_ids, active_keep_indices, active_keep_mask)
                    if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
                        cos, _ = kwargs["position_embeddings"]
                        if cos.shape[1] != seq_len:
                            kwargs["position_embeddings"] = _gather_position_embeddings_with_padding(
                                kwargs["position_embeddings"],
                                active_keep_indices,
                                active_keep_mask,
                            )
                    if getattr(attention_mask, "shape", None) is not None:
                        if attention_mask.shape[-1] != seq_len or (attention_mask.ndim == 4 and attention_mask.shape[-2] != seq_len):
                            attention_mask = _gather_attention_mask_with_padding(attention_mask, active_keep_indices, active_keep_mask)
                    elif isinstance(attention_mask, dict):
                        attention_mask = _gather_attention_mask_with_padding(attention_mask, active_keep_indices, active_keep_mask)

                if is_eval_prefill and self.layer_idx in config["prune_layers"]:
                    # We are at the layer where pruning should happen. We compute attention scores, prune hidden_states,
                    # past_key_values, attention_mask, and position_ids.
                    idx = config["prune_layers"].index(self.layer_idx)
                    keep_r = config["keep_ratios"][idx]

                    # 1. Compute pruning scores (using a proxy: average attention to last token)
                    # We use the previous layer's output (current hidden_states) to compute query-key dot products
                    attn_module = getattr(self.layer, "self_attn", None)
                    if attn_module is None:
                        return self.layer(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_values=past_key_values,
                            **kwargs
                        )

                    q_proj = attn_module.q_proj
                    k_proj = attn_module.k_proj

                    q = q_proj(hidden_states[:, -2:-1]) # Use the second to last token (assuming last is padding or similar, or just use last)
                    k = k_proj(hidden_states)

                    bsz = q.shape[0]
                    head_dim = attn_module.head_dim

                    q, _ = torch.chunk(q.view(bsz, 1, -1, head_dim * 2), 2, dim=-1)
                    q = attn_module.q_norm(q.view(bsz, 1, -1, head_dim)).transpose(1, 2)
                    k = attn_module.k_norm(k.view(bsz, seq_len, -1, head_dim)).transpose(1, 2)
                    if k.shape[1] != q.shape[1]:
                        num_key_value_groups = getattr(attn_module, "num_key_value_groups", max(1, q.shape[1] // k.shape[1]))
                        k = k.repeat_interleave(num_key_value_groups, dim=1)

                    attn_scores = (q * k).sum(dim=-1).mean(dim=1) # [B, S]

                    can_prune_mask = _find_visual_tokens(hidden_states, None)
                    if config.get("method") == "qacr_tf":
                        cfg = config.get("method_config", {})
                        use_true_visual_mask = bool(cfg.get("use_true_visual_mask", False))
                        visual_mask = getattr(model, "_qacr_sota_visual_mask", None)
                        if (
                            use_true_visual_mask
                            and visual_mask is not None
                            and visual_mask.ndim == 2
                            and visual_mask.shape[0] == bsz
                            and visual_mask.shape[1] == seq_len
                            and bsz == 1
                        ):
                            can_prune_mask = visual_mask[0]
                    num_prune_candidates = can_prune_mask.sum().item()
                    num_keep = int(num_prune_candidates * keep_r)
                    num_drop = num_prune_candidates - num_keep
                    capture_trace = bool(config.get("method_config", {}).get("capture_trace", False))
                    cfg = config.get("method_config", {})
                    score_details = None
                    qacr_tf_backend = str(cfg.get("exec_backend", "delete")).strip().lower()
                    if config.get("method") == "qacr_tf":
                        score_details = _qacr_tf_score_details(
                            hidden_states=hidden_states,
                            attn_scores=attn_scores,
                            can_prune_mask=can_prune_mask,
                            query_tail_tokens=int(cfg.get("query_tail_tokens", 64)),
                            attn_weight=float(cfg.get("attn_weight", 0.55)),
                            query_weight=float(cfg.get("query_weight", 0.30)),
                            energy_weight=float(cfg.get("energy_weight", 0.15)),
                            score_mode=str(cfg.get("score_mode", "no_energy")),
                            query_gate_mode=str(cfg.get("query_gate_mode", "auto")),
                        )
                        model._qacr_tf_batch_meta = {
                            "exec_backend": qacr_tf_backend,
                            "realized_anchor_tokens": float(num_prune_candidates if num_drop <= 0 else 0),
                            "realized_contextual_tokens": 0.0,
                            "realized_rescue_tokens": 0.0,
                            "realized_layout_tokens": 0.0,
                            "num_samples": int(bsz),
                        }

                    if (
                        config.get("method") == "qacr_tf"
                        and capture_trace
                        and num_drop <= 0
                    ):
                        qacr_tf_traces = []
                        visual_mask = getattr(model, "_qacr_sota_visual_mask", None)
                        full_keep = torch.arange(seq_len, device=hidden_states.device)
                        query_gate = score_details.get("query_gate")
                        for b in range(bsz):
                            true_visual_positions = None
                            if (
                                visual_mask is not None
                                and visual_mask.ndim == 2
                                and visual_mask.shape[0] == bsz
                                and visual_mask.shape[1] == seq_len
                            ):
                                true_visual_positions = torch.where(visual_mask[b])[0]
                            qacr_tf_traces.append(
                                {
                                    "layer_idx": int(self.layer_idx),
                                    "seq_len": int(seq_len),
                                    "keep_ratio": float(keep_r),
                                    "score_mode": str(cfg.get("score_mode", "no_energy")),
                                    "query_gate_mode": str(score_details.get("query_gate_mode", "off")),
                                    "query_tail_tokens": int(cfg.get("query_tail_tokens", 64)),
                                    "exec_backend": qacr_tf_backend,
                                    "candidate_positions": score_details["candidate_positions"].detach().cpu(),
                                    "can_prune_mask": can_prune_mask.detach().cpu(),
                                    "keep_indices": full_keep.detach().cpu(),
                                    "drop_positions": torch.empty(0, dtype=torch.long),
                                    "anchor_positions": score_details["candidate_positions"].detach().cpu(),
                                    "contextual_positions": torch.empty(0, dtype=torch.long),
                                    "coverage_rescue_positions": torch.empty(0, dtype=torch.long),
                                    "layout_coverage_positions": torch.empty(0, dtype=torch.long),
                                    "merge_assignment": torch.empty((0, 2), dtype=torch.long),
                                    "merge_assignment_stats": {
                                        "num_candidates": int(num_prune_candidates),
                                        "num_selected": int(num_prune_candidates),
                                        "num_anchors": int(num_prune_candidates),
                                        "num_contextual": 0,
                                        "num_rescue": 0,
                                        "num_layout": 0,
                                        "num_merged_sources": 0,
                                    },
                                    "resolved_attn_weight": float(score_details["resolved_attn_weight"]),
                                    "resolved_query_weight": float(score_details["resolved_query_weight"]),
                                    "resolved_energy_weight": float(score_details["resolved_energy_weight"]),
                                    "attn_raw": score_details["attn_raw"][b].detach().cpu(),
                                    "query_raw": score_details["query_raw"][b].detach().cpu(),
                                    "energy_raw": score_details["energy_raw"][b].detach().cpu(),
                                    "attn_norm": score_details["attn_norm"][b].detach().cpu(),
                                    "query_norm": score_details["query_norm"][b].detach().cpu(),
                                    "energy_norm": score_details["energy_norm"][b].detach().cpu(),
                                    "combined_scores": score_details["combined"][b].detach().cpu(),
                                    "query_gate": None if query_gate is None else query_gate[b].detach().cpu(),
                                    "query_reliability_gate": None if query_gate is None else query_gate[b].detach().cpu(),
                                    "query_focus": None if score_details["query_focus"] is None else score_details["query_focus"][b].detach().cpu(),
                                    "query_alignment": None if score_details["query_alignment"] is None else score_details["query_alignment"][b].detach().cpu(),
                                    "query_concentration": None if score_details["query_concentration"] is None else score_details["query_concentration"][b].detach().cpu(),
                                    "query_conflict": None if score_details["query_conflict"] is None else score_details["query_conflict"][b].detach().cpu(),
                                    "tail_window_start": int(max(0, seq_len - score_details["tail"])),
                                    "tail_window_end": int(seq_len),
                                    "true_visual_positions": None if true_visual_positions is None else true_visual_positions.detach().cpu(),
                                }
                            )
                        _store_selection_traces(model, str(config.get("method")), qacr_tf_traces)
                    elif capture_trace and num_drop <= 0:
                        prune_original_idx = torch.where(can_prune_mask)[0]
                        generic_scores = attn_scores[:, can_prune_mask].float()
                        generic_scores_norm = _normalize_per_sample(generic_scores)
                        full_keep = torch.arange(seq_len, device=hidden_states.device)
                        generic_traces = []
                        for b in range(bsz):
                            generic_traces.append(
                                _make_selection_trace(
                                    method_name=str(config.get("method")),
                                    layer_idx=int(self.layer_idx),
                                    seq_len=int(seq_len),
                                    keep_ratio=float(keep_r),
                                    candidate_positions=prune_original_idx,
                                    can_prune_mask=can_prune_mask,
                                    keep_indices=full_keep,
                                    drop_positions=torch.empty(0, dtype=torch.long, device=hidden_states.device),
                                    combined_scores=generic_scores[b],
                                    extra={
                                        "score_mode": str(config.get("method")),
                                        "attn_raw": generic_scores[b],
                                        "attn_norm": generic_scores_norm[b],
                                    },
                                )
                            )
                        _store_selection_traces(model, str(config.get("method")), generic_traces)

                    if num_drop > 0:
                        generic_scores = None
                        generic_scores_norm = None
                        if config.get("method") == "qacr_tf":
                            prune_scores = score_details["combined"]
                        else:
                            prune_scores = attn_scores[:, can_prune_mask].clone()
                            if capture_trace:
                                generic_scores = prune_scores.float()
                                generic_scores_norm = _normalize_per_sample(generic_scores)

                        drop_indices_in_prune = None
                        if config.get("method") != "qacr_tf" or qacr_tf_backend == "delete":
                            _, drop_indices_in_prune = torch.topk(prune_scores, num_drop, dim=1, largest=False)

                        keep_indices_list = []
                        qacr_tf_traces = []
                        updated_hidden_states = hidden_states.clone()
                        anchor_total = 0.0
                        contextual_total = 0.0
                        rescue_total = 0.0
                        layout_total = 0.0
                        prune_original_idx = torch.where(can_prune_mask)[0]
                        for b in range(bsz):
                            keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
                            keep_mask[prune_original_idx] = False

                            if config.get("method") == "qacr_tf" and qacr_tf_backend == "merge":
                                merge_result = _qacr_tf_merge_sample(
                                    candidate_states=hidden_states[b, prune_original_idx, :],
                                    candidate_positions=prune_original_idx,
                                    combined_scores=score_details["combined"][b],
                                    query_scores=score_details["query_norm"][b],
                                    total_keep=num_keep,
                                    anchor_ratio=float(cfg.get("anchor_ratio", 0.60)),
                                    contextual_ratio=float(cfg.get("contextual_ratio", 0.20)),
                                    coverage_rescue_ratio=float(cfg.get("coverage_rescue_ratio", 0.10)),
                                    allow_coverage_rescue=_qacr_tf_should_enable_coverage_rescue(
                                        str(cfg.get("dataset_name", ""))
                                    ),
                                    layout_merge_mode=str(cfg.get("layout_merge_mode", "off")),
                                    layout_merge_weight=float(cfg.get("layout_merge_weight", 0.0)),
                                    layout_coverage_ratio=float(cfg.get("layout_coverage_ratio", 0.0)),
                                )
                                selected_positions = merge_result["selected_positions"]
                                drop_orig = prune_original_idx[~merge_result["selected_mask"]]
                                keep_mask[selected_positions] = True
                                updated_hidden_states[b, selected_positions, :] = merge_result["selected_embeds"].to(
                                    dtype=hidden_states.dtype
                                )
                                anchor_total += float(merge_result["merge_assignment_stats"]["num_anchors"])
                                contextual_total += float(merge_result["merge_assignment_stats"]["num_contextual"])
                                rescue_total += float(merge_result["merge_assignment_stats"]["num_rescue"])
                                layout_total += float(merge_result["merge_assignment_stats"]["num_layout"])
                            else:
                                d_idx = drop_indices_in_prune[b]
                                drop_orig = prune_original_idx[d_idx]
                                keep_mask[prune_original_idx] = True
                                keep_mask[drop_orig] = False
                                selected_positions = prune_original_idx[keep_mask[prune_original_idx]]
                                anchor_total += float(selected_positions.numel())
                                contextual_total += 0.0
                                rescue_total += 0.0
                                layout_total += 0.0

                            keep_indices_list.append(torch.where(keep_mask)[0])
                            if config.get("method") == "qacr_tf" and capture_trace:
                                true_visual_positions = None
                                visual_mask = getattr(model, "_qacr_sota_visual_mask", None)
                                if (
                                    visual_mask is not None
                                    and visual_mask.ndim == 2
                                    and visual_mask.shape[0] == bsz
                                    and visual_mask.shape[1] == seq_len
                                ):
                                    true_visual_positions = torch.where(visual_mask[b])[0]
                                query_gate = score_details.get("query_gate")
                                qacr_tf_traces.append(
                                        _make_selection_trace(
                                            method_name="qacr_tf",
                                            layer_idx=int(self.layer_idx),
                                            seq_len=int(seq_len),
                                            keep_ratio=float(keep_r),
                                            candidate_positions=score_details["candidate_positions"],
                                            can_prune_mask=can_prune_mask,
                                            keep_indices=keep_indices_list[-1],
                                            drop_positions=drop_orig,
                                            combined_scores=score_details["combined"][b],
                                            extra={
                                                "score_mode": str(cfg.get("score_mode", "no_energy")),
                                                "query_gate_mode": str(score_details.get("query_gate_mode", "off")),
                                                "query_tail_tokens": int(cfg.get("query_tail_tokens", 64)),
                                                "exec_backend": qacr_tf_backend,
                                                "resolved_attn_weight": float(score_details["resolved_attn_weight"]),
                                                "resolved_query_weight": float(score_details["resolved_query_weight"]),
                                                "resolved_energy_weight": float(score_details["resolved_energy_weight"]),
                                                "attn_raw": score_details["attn_raw"][b],
                                                "query_raw": score_details["query_raw"][b],
                                            "energy_raw": score_details["energy_raw"][b],
                                                "attn_norm": score_details["attn_norm"][b],
                                                "query_norm": score_details["query_norm"][b],
                                                "energy_norm": score_details["energy_norm"][b],
                                                "query_gate": None if query_gate is None else query_gate[b],
                                                "query_reliability_gate": None if query_gate is None else query_gate[b],
                                                "query_focus": None if score_details["query_focus"] is None else score_details["query_focus"][b],
                                                "query_alignment": None if score_details["query_alignment"] is None else score_details["query_alignment"][b],
                                                "query_concentration": None if score_details["query_concentration"] is None else score_details["query_concentration"][b],
                                                "query_conflict": None if score_details["query_conflict"] is None else score_details["query_conflict"][b],
                                                "anchor_positions": selected_positions if qacr_tf_backend != "merge" else merge_result["anchor_positions"],
                                                "contextual_positions": torch.empty(0, dtype=torch.long, device=hidden_states.device) if qacr_tf_backend != "merge" else merge_result["contextual_positions"],
                                                "coverage_rescue_positions": torch.empty(0, dtype=torch.long, device=hidden_states.device) if qacr_tf_backend != "merge" else merge_result["coverage_rescue_positions"],
                                                "layout_coverage_positions": torch.empty(0, dtype=torch.long, device=hidden_states.device) if qacr_tf_backend != "merge" else merge_result["layout_coverage_positions"],
                                                "merge_assignment": torch.empty((0, 2), dtype=torch.long, device=hidden_states.device) if qacr_tf_backend != "merge" else merge_result["merge_assignment"],
                                                "merge_assignment_stats": {
                                                    "num_candidates": int(num_prune_candidates),
                                                    "num_selected": int(selected_positions.numel()) if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_selected"]),
                                                    "num_anchors": int(selected_positions.numel()) if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_anchors"]),
                                                    "num_contextual": 0 if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_contextual"]),
                                                    "num_rescue": 0 if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_rescue"]),
                                                    "num_layout": 0 if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_layout"]),
                                                    "num_merged_sources": 0 if qacr_tf_backend != "merge" else int(merge_result["merge_assignment_stats"]["num_merged_sources"]),
                                                    "layout_merge_mode": str(cfg.get("layout_merge_mode", "off")),
                                                    "layout_merge_weight": float(cfg.get("layout_merge_weight", 0.0)),
                                                },
                                                "tail_window_start": int(max(0, seq_len - score_details["tail"])),
                                                "tail_window_end": int(seq_len),
                                                "true_visual_positions": None if true_visual_positions is None else true_visual_positions,
                                            },
                                        )
                                )
                            elif capture_trace:
                                qacr_tf_traces.append(
                                    _make_selection_trace(
                                        method_name=str(config.get("method")),
                                        layer_idx=int(self.layer_idx),
                                        seq_len=int(seq_len),
                                        keep_ratio=float(keep_r),
                                        candidate_positions=torch.where(can_prune_mask)[0],
                                        can_prune_mask=can_prune_mask,
                                        keep_indices=keep_indices_list[-1],
                                        drop_positions=drop_orig,
                                        combined_scores=None if generic_scores is None else generic_scores[b],
                                        extra={
                                            "score_mode": str(config.get("method")),
                                            "attn_raw": None if generic_scores is None else generic_scores[b],
                                            "attn_norm": None if generic_scores_norm is None else generic_scores_norm[b],
                                        },
                                    )
                                )

                        keep_indices = torch.stack(keep_indices_list, dim=0) # [B, new_seq_len]
                        new_seq_len = keep_indices.shape[1]
                        if config.get("method") == "qacr_tf":
                            model._qacr_tf_batch_meta = {
                                "exec_backend": qacr_tf_backend,
                                "realized_anchor_tokens": anchor_total / max(float(bsz), 1.0),
                                "realized_contextual_tokens": contextual_total / max(float(bsz), 1.0),
                                "realized_rescue_tokens": rescue_total / max(float(bsz), 1.0),
                                "realized_layout_tokens": layout_total / max(float(bsz), 1.0),
                                "num_samples": int(bsz),
                            }
                        if capture_trace:
                            _store_selection_traces(model, str(config.get("method")), qacr_tf_traces)

                        if model._sota_prune_events == 0:
                            model._sota_tracked_original_length = seq_len
                        model._sota_tracked_pruned_length = new_seq_len
                        model._sota_prune_events += 1
                        model._sota_active_keep_indices = keep_indices
                        model._sota_active_keep_mask = None
                        visual_mask = getattr(model, "_qacr_sota_visual_mask", None)
                        if (
                            visual_mask is not None
                            and visual_mask.ndim == 2
                            and visual_mask.shape[0] == keep_indices.shape[0]
                            and visual_mask.shape[1] == seq_len
                        ):
                            model._qacr_sota_visual_mask = _gather_bool_mask_with_padding(visual_mask, keep_indices)

                        # Apply Pruning to hidden_states
                        hidden_states = _gather_sequence_with_padding(updated_hidden_states, keep_indices)

                        # Apply to position_ids if present. position_ids shape depends on implementation (usually 3D for Qwen2VL)
                        if position_ids is not None:
                            position_ids = _gather_position_ids_with_padding(position_ids, keep_indices)

                        # Apply to position_embeddings
                        if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
                            kwargs["position_embeddings"] = _gather_position_embeddings_with_padding(kwargs["position_embeddings"], keep_indices)

                        # Apply to attention_mask if present
                        if getattr(attention_mask, "shape", None) is not None:
                            attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices)
                        elif isinstance(attention_mask, dict): # Qwen2VL custom mask mapping
                            attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices)

                        # Apply to past_key_values
                        if past_key_values is not None:
                            for l_idx in range(self.layer_idx):
                                if l_idx < len(past_key_values.key_cache):
                                    k_v = past_key_values.key_cache[l_idx] # [B, num_heads, S, head_dim]
                                    v_v = past_key_values.value_cache[l_idx]
                                    if k_v is None or v_v is None:
                                        continue
                                    k_v = torch.gather(k_v, 2, keep_indices.unsqueeze(1).unsqueeze(-1).expand(-1, k_v.shape[1], -1, k_v.shape[-1]))
                                    v_v = torch.gather(v_v, 2, keep_indices.unsqueeze(1).unsqueeze(-1).expand(-1, v_v.shape[1], -1, v_v.shape[-1]))
                                    past_key_values.key_cache[l_idx] = k_v
                                    past_key_values.value_cache[l_idx] = v_v

                        # Save the keep_indices on the model so we can prune cache again during decode phase if necessary?
                        # No, during decode phase seq_len=1, the cache is already pruned!
                        # When decoding, past_key_values has length new_seq_len.
                        # Wait! During decode, Qwen2VL update `position_ids` using cache length!
                        # Qwen2VL natively uses `past_key_values.get_seq_length()` to determine `position_ids`.
                        # Since we truncated `past_key_values`, the `past_seen_tokens` will drop!
                        # This ruins relative position IDs for generation.
                        # To fix: we must preserve `get_seq_length()` or spoof it.
                        model._sota_cache_length_offset = getattr(model, "_sota_cache_length_offset", 0) + num_drop

                # Call original layer
                out = self.layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **kwargs
                )

                # If out is a tuple, we return it but we override hidden_states just in case
                if isinstance(out, tuple):
                    return out
                return out

        wrapper = PruningWrapper(orig_layer, i)
        wrapper.train(orig_layer.training)
        llm.layers[i] = wrapper

    # During decode, generation uses the cache length to build absolute position IDs.
    # After pruning we want the true cache size for masking, but an offsetted text position.
    orig_text_forward = llm.forward
    def offset_text_forward(self, *args, **kwargs):
        if "past_key_values" in kwargs and kwargs["past_key_values"] is not None:
            cache_length_offset = getattr(model, "_sota_cache_length_offset", 0)
            attention_mask = kwargs.get("attention_mask")
            inputs_embeds = kwargs.get("inputs_embeds")
            input_ids = kwargs.get("input_ids")
            if inputs_embeds is not None:
                batch_size, seq_len = inputs_embeds.shape[:2]
                device = inputs_embeds.device
            elif input_ids is not None:
                batch_size, seq_len = input_ids.shape[:2]
                device = input_ids.device
            elif len(args) > 0 and torch.is_tensor(args[0]):
                batch_size, seq_len = args[0].shape[:2]
                device = args[0].device
            else:
                batch_size = attention_mask.shape[0]
                seq_len = 1
                device = attention_mask.device
            if torch.is_tensor(cache_length_offset):
                has_offset = bool(torch.any(cache_length_offset != 0).item())
            else:
                has_offset = bool(cache_length_offset)
            active_keep_indices = getattr(model, "_sota_active_keep_indices", None)
            if active_keep_indices is not None and attention_mask is not None:
                decode_keep, decode_valid = _build_decode_keep_indices(
                    active_keep_indices,
                    int(attention_mask.shape[-1]),
                    1,
                    getattr(model, "_sota_active_keep_mask", None),
                )
                if getattr(attention_mask, "ndim", None) == 2 and attention_mask.shape[1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                elif getattr(attention_mask, "ndim", None) == 4 and attention_mask.shape[-1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                attention_mask = kwargs.get("attention_mask")
            decode_position_ids = _compute_decode_position_ids(
                attention_mask,
                current_len=seq_len,
                rope_deltas=getattr(model.model, "rope_deltas", None),
                cache_length_offset=cache_length_offset,
            )
            if decode_position_ids is not None:
                kwargs["position_ids"] = decode_position_ids
            elif has_offset:
                pkv = kwargs["past_key_values"]
                position_ids = kwargs.get("position_ids")
                if position_ids is None:
                    past_seen_tokens = pkv.get_seq_length()
                    position_ids = torch.arange(seq_len, device=device).view(1, -1)
                    position_ids = position_ids + past_seen_tokens
                    kwargs["position_ids"] = _offset_position_ids(position_ids.expand(batch_size, -1), cache_length_offset)
                else:
                    kwargs["position_ids"] = _offset_position_ids(position_ids, cache_length_offset)
        return orig_text_forward(*args, **kwargs)

    llm.forward = types.MethodType(offset_text_forward, llm)


def apply_fastv(model, prune_layer_idx=3, keep_ratio=0.45, capture_trace=False):
    patch_qwen2vl_text_model_forward(
        model,
        [prune_layer_idx],
        [keep_ratio],
        "fastv",
        method_config={"capture_trace": bool(capture_trace)},
    )

def apply_lvpruning(model, prune_layer_indices=[3, 7, 11], keep_ratios=[0.8, 0.6, 0.45], capture_trace=False):
    patch_qwen2vl_text_model_forward(
        model,
        prune_layer_indices,
        keep_ratios,
        "lvpruning",
        method_config={"capture_trace": bool(capture_trace)},
    )


def apply_sparsevlm(model, retained_tokens=128):
    """Patch Qwen3.5-VL text model with a SparseVLM-like multi-stage query-guided pruning path."""
    assert hasattr(model, "model"), "Expected multimodal model with `.model`."
    qwen_model = model.model
    llm = qwen_model.language_model

    stage_token_table = {
        192: [300, 200, 110],
        128: [303, 110, 36],
        96: [238, 48, 26],
        64: [66, 30, 17],
    }
    if retained_tokens not in stage_token_table:
        raise ValueError(f"Unsupported retained_tokens={retained_tokens}; choose from {sorted(stage_token_table)}")

    if hasattr(model, "_sparsevlm_patched") and model._sparsevlm_patched:
        model._sparsevlm_config = {"retained_tokens": int(retained_tokens)}
        return

    model._sparsevlm_patched = True
    model._sparsevlm_config = {"retained_tokens": int(retained_tokens)}
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = None
    model._sota_cache_length_offset = 0
    model._sota_active_keep_indices = None
    model._sota_active_keep_mask = None
    model._sparsevlm_visual_mask = None
    model._sparsevlm_text_mask = None

    orig_qwen_forward = qwen_model.forward

    def sparse_qwen_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if mm_token_type_ids is not None and inputs_embeds is None and input_ids is not None and past_key_values is None:
            if attention_mask is not None and getattr(attention_mask, "ndim", None) == 2:
                valid_mask = attention_mask.to(device=mm_token_type_ids.device, dtype=torch.bool)
            else:
                valid_mask = torch.ones_like(mm_token_type_ids, dtype=torch.bool)
            visual_mask = (mm_token_type_ids == 1) & valid_mask
            text_mask = (~visual_mask) & valid_mask
            model._sparsevlm_visual_mask = visual_mask
            model._sparsevlm_text_mask = text_mask
        return orig_qwen_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

    qwen_model.forward = types.MethodType(sparse_qwen_forward, qwen_model)

    prune_layers = [2, 6, 15]

    for i in range(len(llm.layers)):
        orig_layer = llm.layers[i]

        class SparseWrapper(nn.Module):
            def __init__(self, layer, layer_idx):
                super().__init__()
                self.layer = layer
                self.layer_idx = layer_idx

            def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
                seq_len = hidden_states.shape[1]
                is_eval_prefill = (seq_len > 1) and not self.training
                active_keep_indices = getattr(model, "_sota_active_keep_indices", None)
                active_keep_mask = _full_keep_valid_mask(
                    active_keep_indices,
                    getattr(model, "_sota_active_keep_mask", None),
                )
                if (
                    is_eval_prefill
                    and active_keep_indices is not None
                    and active_keep_indices.shape[0] == hidden_states.shape[0]
                    and active_keep_indices.shape[1] == seq_len
                ):
                    if position_ids is not None and position_ids.shape[-1] != seq_len:
                        position_ids = _gather_position_ids_with_padding(position_ids, active_keep_indices, active_keep_mask)
                    if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
                        cos, _ = kwargs["position_embeddings"]
                        if cos.shape[1] != seq_len:
                            kwargs["position_embeddings"] = _gather_position_embeddings_with_padding(
                                kwargs["position_embeddings"],
                                active_keep_indices,
                                active_keep_mask,
                            )
                    if getattr(attention_mask, "shape", None) is not None:
                        if attention_mask.shape[-1] != seq_len or (attention_mask.ndim == 4 and attention_mask.shape[-2] != seq_len):
                            attention_mask = _gather_attention_mask_with_padding(attention_mask, active_keep_indices, active_keep_mask)
                    elif isinstance(attention_mask, dict):
                        attention_mask = _gather_attention_mask_with_padding(attention_mask, active_keep_indices, active_keep_mask)

                if is_eval_prefill and self.layer_idx in prune_layers:
                    visual_mask = getattr(model, "_sparsevlm_visual_mask", None)
                    text_mask = getattr(model, "_sparsevlm_text_mask", None)
                    if (
                        visual_mask is not None
                        and text_mask is not None
                        and visual_mask.shape[0] == hidden_states.shape[0]
                        and visual_mask.shape[1] == seq_len
                    ):
                        attn_module = getattr(self.layer, "self_attn", None)
                        if attn_module is not None:
                            keep_indices_list = []
                            dropped_counts = []
                            current_valid_lengths = (visual_mask | text_mask).to(dtype=torch.long).sum(dim=1)
                            any_pruned = False

                            stage_idx = prune_layers.index(self.layer_idx)
                            base_target = stage_token_table[retained_tokens][stage_idx]

                            for batch_idx in range(hidden_states.shape[0]):
                                visual_positions = torch.where(visual_mask[batch_idx])[0]
                                text_positions = torch.where(text_mask[batch_idx])[0]
                                keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
                                dropped = 0

                                if visual_positions.numel() > 1 and text_positions.numel() > 0:
                                    text_states = hidden_states[batch_idx : batch_idx + 1, text_positions, :]
                                    visual_states = hidden_states[batch_idx : batch_idx + 1, visual_positions, :]

                                    q = attn_module.q_proj(text_states)
                                    k = attn_module.k_proj(visual_states)

                                    q = attn_module.q_norm(
                                        q.view(1, text_states.shape[1], -1, attn_module.head_dim)
                                    ).transpose(1, 2)
                                    k = attn_module.k_norm(
                                        k.view(1, visual_states.shape[1], -1, attn_module.head_dim)
                                    ).transpose(1, 2)
                                    if k.shape[1] != q.shape[1]:
                                        groups = max(1, q.shape[1] // k.shape[1])
                                        k = k.repeat_interleave(groups, dim=1)

                                    scores = torch.matmul(q, k.transpose(-1, -2)).mean(dim=1).mean(dim=1)[0]
                                    scaled_target = max(
                                        1,
                                        min(
                                            int(visual_positions.numel()) - 1,
                                            int(round(base_target * float(visual_positions.numel()) / 576.0)),
                                        ),
                                    )
                                    keep_local = torch.topk(scores, scaled_target, largest=True).indices
                                    keep_visual_positions = torch.sort(visual_positions[keep_local]).values

                                    keep_mask[visual_positions] = False
                                    keep_mask[keep_visual_positions] = True
                                    dropped = int(visual_positions.numel() - keep_visual_positions.numel())
                                    any_pruned = any_pruned or dropped > 0

                                keep_indices_list.append(torch.where(keep_mask)[0])
                                dropped_counts.append(dropped)

                            if any_pruned:
                                keep_indices, keep_valid_mask = _build_left_padded_keep_indices(keep_indices_list)
                                dropped_tensor = torch.tensor(dropped_counts, dtype=torch.long, device=hidden_states.device).view(-1, 1)
                                pruned_valid_lengths = current_valid_lengths - dropped_tensor.squeeze(1)

                                if model._sota_prune_events == 0:
                                    model._sota_tracked_original_length = int(current_valid_lengths.sum().item())
                                model._sota_tracked_pruned_length = int(pruned_valid_lengths.sum().item())
                                model._sota_prune_events += 1
                                model._sota_compute_ratio = float(model._sota_tracked_pruned_length) / max(
                                    float(model._sota_tracked_original_length),
                                    1.0,
                                )
                                model._sota_active_keep_indices = keep_indices
                                model._sota_active_keep_mask = keep_valid_mask
                                model._sota_cache_length_offset = _as_batch_long_offsets(
                                    model._sota_cache_length_offset,
                                    hidden_states.shape[0],
                                    hidden_states.device,
                                ) + dropped_tensor

                                hidden_states = _gather_sequence_with_padding(hidden_states, keep_indices, keep_valid_mask)
                                position_ids = _gather_position_ids_with_padding(position_ids, keep_indices, keep_valid_mask)
                                if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
                                    kwargs["position_embeddings"] = _gather_position_embeddings_with_padding(
                                        kwargs["position_embeddings"],
                                        keep_indices,
                                        keep_valid_mask,
                                    )
                                if getattr(attention_mask, "shape", None) is not None:
                                    attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices, keep_valid_mask)
                                elif isinstance(attention_mask, dict):
                                    attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices, keep_valid_mask)
                                if past_key_values is not None:
                                    for l_idx in range(self.layer_idx):
                                        if l_idx < len(past_key_values.key_cache):
                                            k_v = past_key_values.key_cache[l_idx]
                                            v_v = past_key_values.value_cache[l_idx]
                                            if k_v is None or v_v is None:
                                                continue
                                            k_v = torch.gather(
                                                k_v,
                                                2,
                                                keep_indices.unsqueeze(1).unsqueeze(-1).expand(-1, k_v.shape[1], -1, k_v.shape[-1]),
                                            )
                                            v_v = torch.gather(
                                                v_v,
                                                2,
                                                keep_indices.unsqueeze(1).unsqueeze(-1).expand(-1, v_v.shape[1], -1, v_v.shape[-1]),
                                            )
                                            past_key_values.key_cache[l_idx] = k_v
                                            past_key_values.value_cache[l_idx] = v_v
                                model._sparsevlm_visual_mask = _gather_bool_mask_with_padding(
                                    model._sparsevlm_visual_mask,
                                    keep_indices,
                                    keep_valid_mask,
                                )
                                model._sparsevlm_text_mask = _gather_bool_mask_with_padding(
                                    model._sparsevlm_text_mask,
                                    keep_indices,
                                    keep_valid_mask,
                                )

                out = self.layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **kwargs,
                )
                if isinstance(out, tuple):
                    return out
                return out

        wrapper = SparseWrapper(orig_layer, i)
        wrapper.train(orig_layer.training)
        llm.layers[i] = wrapper

    orig_text_forward = llm.forward

    def sparse_text_forward(self, *args, **kwargs):
        if "past_key_values" in kwargs and kwargs["past_key_values"] is not None:
            cache_length_offset = getattr(model, "_sota_cache_length_offset", 0)
            attention_mask = kwargs.get("attention_mask")
            inputs_embeds = kwargs.get("inputs_embeds")
            input_ids = kwargs.get("input_ids")
            if inputs_embeds is not None:
                batch_size, seq_len = inputs_embeds.shape[:2]
                device = inputs_embeds.device
            elif input_ids is not None:
                batch_size, seq_len = input_ids.shape[:2]
                device = input_ids.device
            else:
                batch_size = attention_mask.shape[0]
                seq_len = 1
                device = attention_mask.device
            if torch.is_tensor(cache_length_offset):
                has_offset = bool(torch.any(cache_length_offset != 0).item())
            else:
                has_offset = bool(cache_length_offset)
            active_keep_indices = getattr(model, "_sota_active_keep_indices", None)
            if active_keep_indices is not None and attention_mask is not None:
                decode_keep, decode_valid = _build_decode_keep_indices(
                    active_keep_indices,
                    int(attention_mask.shape[-1]),
                    1,
                    getattr(model, "_sota_active_keep_mask", None),
                )
                if getattr(attention_mask, "ndim", None) == 2 and attention_mask.shape[1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                elif getattr(attention_mask, "ndim", None) == 4 and attention_mask.shape[-1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                attention_mask = kwargs.get("attention_mask")
            decode_position_ids = _compute_decode_position_ids(
                attention_mask,
                current_len=seq_len,
                rope_deltas=getattr(model.model, "rope_deltas", None),
                cache_length_offset=cache_length_offset,
            )
            if decode_position_ids is not None:
                kwargs["position_ids"] = decode_position_ids
            elif has_offset:
                pkv = kwargs["past_key_values"]
                position_ids = kwargs.get("position_ids")
                if position_ids is None:
                    past_seen_tokens = pkv.get_seq_length()
                    position_ids = torch.arange(seq_len, device=device).view(1, -1)
                    position_ids = position_ids + past_seen_tokens
                    kwargs["position_ids"] = _offset_position_ids(position_ids.expand(batch_size, -1), cache_length_offset)
                else:
                    kwargs["position_ids"] = _offset_position_ids(position_ids, cache_length_offset)
        return orig_text_forward(*args, **kwargs)

    llm.forward = types.MethodType(sparse_text_forward, llm)


def apply_vispruner(
    model,
    retained_tokens=128,
    important_ratio=0.5,
    target_compute=None,
    min_retained_tokens=1,
    max_retained_tokens=None,
):
    """Patch Qwen3.5-VL with a VisPruner-like prefill visual token selection path."""
    assert hasattr(model, "model"), "Expected top-level multimodal model with `.model`."
    qwen_model = model.model

    if hasattr(model, "_vispruner_patched") and model._vispruner_patched:
        model._vispruner_config = {
            "retained_tokens": int(retained_tokens),
            "important_ratio": float(important_ratio),
            "target_compute": (None if target_compute is None else float(target_compute)),
            "min_retained_tokens": int(min_retained_tokens),
            "max_retained_tokens": (None if max_retained_tokens is None else int(max_retained_tokens)),
        }
        return

    model._vispruner_patched = True
    model._vispruner_config = {
        "retained_tokens": int(retained_tokens),
        "important_ratio": float(important_ratio),
        "target_compute": (None if target_compute is None else float(target_compute)),
        "min_retained_tokens": int(min_retained_tokens),
        "max_retained_tokens": (None if max_retained_tokens is None else int(max_retained_tokens)),
    }
    model._vispruner_active_keep_indices = None
    model._vispruner_active_keep_mask = None
    model._vispruner_cache_length_offset = 0
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = None

    orig_forward = qwen_model.forward
    llm = qwen_model.language_model

    def vispruner_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        prefill_with_images = (
            pixel_values is not None
            and input_ids is not None
            and past_key_values is None
        )
        all_image_embeds = None

        if pixel_values is not None:
            image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            image_embeds = image_outputs.pooler_output
            all_image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=all_image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, all_image_embeds)

        if pixel_values_videos is not None:
            video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
            video_embeds = video_outputs.pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        if prefill_with_images:
            image_positions_per_sample, image_embeds_per_sample = _group_image_embeds_by_sample(
                input_ids,
                image_embeds,
                self.config.image_token_id,
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
                hidden_size=inputs_embeds.shape[-1],
            )
            if any(int(image_positions.numel()) > 0 for image_positions in image_positions_per_sample):
                cfg = model._vispruner_config
                seq_len = int(input_ids.shape[1])
                inputs_embeds = inputs_embeds.clone()
                keep_indices_list = []
                kept_valid_lengths = []
                dropped_counts = []
                selection_traces = []
                valid_lengths = _compute_valid_lengths(attention_mask, input_ids.shape[0], seq_len, input_ids.device)

                for batch_idx, (image_positions, sample_image_embeds) in enumerate(zip(image_positions_per_sample, image_embeds_per_sample)):
                    visual_tokens = int(image_positions.numel())
                    keep_mask = torch.ones(seq_len, dtype=torch.bool, device=input_ids.device)
                    kept_valid_length = int(valid_lengths[batch_idx].item())
                    dropped = 0

                    if visual_tokens > 0 and sample_image_embeds.numel() > 0:
                        text_tokens = max(0, int(valid_lengths[batch_idx].item()) - visual_tokens)
                        retained_for_sample = min(int(cfg["retained_tokens"]), visual_tokens)
                        target_compute = cfg.get("target_compute")
                        if target_compute is not None:
                            target_compute = max(0.0, min(1.0, float(target_compute)))
                            desired_total_tokens = int(round(target_compute * int(valid_lengths[batch_idx].item())))
                            retained_for_sample = desired_total_tokens - text_tokens

                            max_retained = cfg.get("max_retained_tokens")
                            if max_retained is None:
                                max_retained = visual_tokens
                            else:
                                max_retained = max(1, min(int(max_retained), visual_tokens))

                            min_retained = max(1, min(int(cfg.get("min_retained_tokens", 1)), max_retained))
                            retained_for_sample = max(min_retained, min(max_retained, retained_for_sample))

                        kept_rel, kept_embeds = _vispruner_select_tokens(
                            sample_image_embeds,
                            retained_tokens=retained_for_sample,
                            important_ratio=cfg["important_ratio"],
                        )
                        selected_abs_positions = image_positions[kept_rel]
                        inputs_embeds[batch_idx, selected_abs_positions] = kept_embeds

                        keep_mask[image_positions] = False
                        keep_mask[selected_abs_positions] = True
                        dropped = int(image_positions.numel() - selected_abs_positions.numel())
                        kept_valid_length = int(valid_lengths[batch_idx].item()) - dropped

                        selection_traces.append(
                            _make_selection_trace(
                                method_name="vispruner",
                                layer_idx=0,
                                seq_len=int(valid_lengths[batch_idx].item()),
                                keep_ratio=float(kept_valid_length) / max(float(valid_lengths[batch_idx].item()), 1.0),
                                candidate_positions=image_positions,
                                can_prune_mask=(input_ids[batch_idx] == self.config.image_token_id),
                                keep_indices=torch.where(keep_mask)[0],
                                drop_positions=image_positions[torch.isin(image_positions, selected_abs_positions, assume_unique=False, invert=True)],
                                combined_scores=sample_image_embeds.norm(dim=-1),
                                extra={
                                    "score_mode": "vispruner",
                                    "important_ratio": float(cfg["important_ratio"]),
                                    "retained_tokens": int(retained_for_sample),
                                    "selected_abs_positions": selected_abs_positions,
                                },
                            )
                        )

                    keep_indices_list.append(torch.where(keep_mask)[0])
                    kept_valid_lengths.append(kept_valid_length)
                    dropped_counts.append(dropped)

                keep_indices, keep_valid_mask = _build_left_padded_keep_indices(keep_indices_list)
                dropped_tensor = torch.tensor(dropped_counts, dtype=torch.long, device=input_ids.device).view(-1, 1)
                model._sota_tracked_original_length = int(valid_lengths.sum().item())
                model._sota_tracked_pruned_length = int(sum(kept_valid_lengths))
                model._sota_prune_events += 1
                model._sota_compute_ratio = float(model._sota_tracked_pruned_length) / max(float(model._sota_tracked_original_length), 1.0)
                model._vispruner_active_keep_indices = keep_indices
                model._vispruner_active_keep_mask = keep_valid_mask
                model._vispruner_cache_length_offset = dropped_tensor
                model._sota_last_trace = selection_traces if selection_traces else None

                inputs_embeds = _gather_sequence_with_padding(inputs_embeds, keep_indices, keep_valid_mask)
                if attention_mask is not None:
                    attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices, keep_valid_mask)
                position_ids = _gather_position_ids_with_padding(position_ids, keep_indices, keep_valid_mask)
                if mm_token_type_ids is not None:
                    mm_token_type_ids = _gather_token_ids_with_padding(mm_token_type_ids, keep_indices, keep_valid_mask)

        return orig_forward(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=None,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

    qwen_model.forward = types.MethodType(vispruner_forward, qwen_model)

    orig_text_forward = llm.forward

    def vispruner_text_forward(self, *args, **kwargs):
        if "past_key_values" in kwargs and kwargs["past_key_values"] is not None:
            cache_length_offset = getattr(model, "_vispruner_cache_length_offset", 0)
            attention_mask = kwargs.get("attention_mask")
            inputs_embeds = kwargs.get("inputs_embeds")
            input_ids = kwargs.get("input_ids")
            if inputs_embeds is not None:
                batch_size, seq_len = inputs_embeds.shape[:2]
                device = inputs_embeds.device
            elif input_ids is not None:
                batch_size, seq_len = input_ids.shape[:2]
                device = input_ids.device
            else:
                batch_size = attention_mask.shape[0]
                seq_len = 1
                device = attention_mask.device
            if torch.is_tensor(cache_length_offset):
                has_offset = bool(torch.any(cache_length_offset != 0).item())
            else:
                has_offset = bool(cache_length_offset)
            active_keep_indices = getattr(model, "_vispruner_active_keep_indices", None)
            if active_keep_indices is not None and attention_mask is not None:
                decode_keep, decode_valid = _build_decode_keep_indices(
                    active_keep_indices,
                    int(attention_mask.shape[-1]),
                    1,
                    getattr(model, "_vispruner_active_keep_mask", None),
                )
                if getattr(attention_mask, "ndim", None) == 2 and attention_mask.shape[1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                elif getattr(attention_mask, "ndim", None) == 4 and attention_mask.shape[-1] != decode_keep.shape[1]:
                    kwargs["attention_mask"] = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                attention_mask = kwargs.get("attention_mask")
            decode_position_ids = _compute_decode_position_ids(
                attention_mask,
                current_len=seq_len,
                rope_deltas=getattr(model.model, "rope_deltas", None),
                cache_length_offset=cache_length_offset,
            )
            if decode_position_ids is not None:
                kwargs["position_ids"] = decode_position_ids
            elif has_offset:
                pkv = kwargs["past_key_values"]
                position_ids = kwargs.get("position_ids")
                if position_ids is None:
                    past_seen_tokens = pkv.get_seq_length()
                    position_ids = torch.arange(seq_len, device=device).view(1, -1)
                    position_ids = position_ids + past_seen_tokens
                    kwargs["position_ids"] = _offset_position_ids(position_ids.expand(batch_size, -1), cache_length_offset)
                else:
                    kwargs["position_ids"] = _offset_position_ids(position_ids, cache_length_offset)
        return orig_text_forward(*args, **kwargs)

    llm.forward = types.MethodType(vispruner_text_forward, llm)


def apply_shortv(model, replaced_layers=None):
    """Patch Qwen3.5-VL with a ShortV-like visual token freezing path."""
    assert hasattr(model, "model"), "Expected multimodal model with `.model`."
    qwen_model = model.model
    llm = qwen_model.language_model

    num_layers = len(llm.layers)
    if replaced_layers is None:
        # A simple depth-spread schedule inspired by ShortV's many ineffective layers.
        default_count = min(18, max(8, int(round(num_layers * 0.55))))
        candidates = torch.linspace(0, num_layers - 1, steps=default_count).round().to(torch.long).tolist()
        replaced_layers = sorted(set(int(x) for x in candidates))
    else:
        replaced_layers = sorted(set(int(x) for x in replaced_layers if 0 <= int(x) < num_layers))

    if hasattr(model, "_shortv_patched") and model._shortv_patched:
        model._shortv_config = {"replaced_layers": replaced_layers}
        return

    model._shortv_patched = True
    model._shortv_config = {"replaced_layers": replaced_layers}
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = 1.0
    model._shortv_visual_mask = None

    orig_qwen_forward = qwen_model.forward

    def shortv_qwen_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if mm_token_type_ids is not None and past_key_values is None:
            visual_mask = (mm_token_type_ids == 1)
            model._shortv_visual_mask = visual_mask
            seq_len = int(visual_mask.shape[1])
            visual_fraction = float(visual_mask.float().mean().item())
            replaced_fraction = len(replaced_layers) / max(num_layers, 1)
            # Proxy compute reduction: freezing visual tokens only helps on replaced layers.
            compute_ratio = 1.0 - replaced_fraction * visual_fraction
            compute_ratio = max(0.35, min(1.0, compute_ratio))
            model._sota_compute_ratio = compute_ratio
            model._sota_tracked_original_length = seq_len
            model._sota_tracked_pruned_length = int(round(seq_len * compute_ratio))
            model._sota_prune_events = 1
        return orig_qwen_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            **kwargs,
        )

    qwen_model.forward = types.MethodType(shortv_qwen_forward, qwen_model)

    for i in replaced_layers:
        orig_layer = llm.layers[i]

        class ShortVWrapper(nn.Module):
            def __init__(self, layer, layer_idx):
                super().__init__()
                self.layer = layer
                self.layer_idx = layer_idx

            def forward(self, hidden_states, *args, **kwargs):
                seq_len = hidden_states.shape[1]
                visual_mask = getattr(model, "_shortv_visual_mask", None)
                freeze_visual = (
                    visual_mask is not None
                    and seq_len > 1
                    and visual_mask.shape[0] == hidden_states.shape[0]
                    and visual_mask.shape[1] == seq_len
                    and not self.training
                )
                frozen_input = hidden_states
                out = self.layer(hidden_states, *args, **kwargs)
                if not freeze_visual:
                    return out
                if isinstance(out, tuple):
                    hidden = out[0]
                    hidden = torch.where(visual_mask.unsqueeze(-1), frozen_input, hidden)
                    return (hidden,) + out[1:]
                return torch.where(visual_mask.unsqueeze(-1), frozen_input, out)

        wrapper = ShortVWrapper(orig_layer, i)
        wrapper.train(orig_layer.training)
        llm.layers[i] = wrapper


def apply_visionzip(model, dominant_keep_ratio=0.45, contextual_keep_ratio=0.05, capture_trace=False):
    """Patch Qwen3.5-VL model.forward with a VisionZip-style prefill compression path."""
    assert hasattr(model, "model"), "Expected top-level multimodal model with `.model`."
    qwen_model = model.model

    if hasattr(model, "_visionzip_patched") and model._visionzip_patched:
        model._visionzip_config = {
            "dominant_keep_ratio": float(dominant_keep_ratio),
            "contextual_keep_ratio": float(contextual_keep_ratio),
            "capture_trace": bool(capture_trace),
        }
        return

    model._visionzip_patched = True
    model._visionzip_config = {
        "dominant_keep_ratio": float(dominant_keep_ratio),
        "contextual_keep_ratio": float(contextual_keep_ratio),
        "capture_trace": bool(capture_trace),
    }
    model._visionzip_active_keep_indices = None
    model._visionzip_active_keep_mask = None
    model._visionzip_cache_length_offset = 0
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0
    model._sota_compute_ratio = None
    model._sota_last_trace = None

    orig_forward = qwen_model.forward

    def visionzip_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        prefill_with_images = (
            pixel_values is not None
            and input_ids is not None
            and past_key_values is None
        )
        all_image_embeds = None

        if pixel_values is not None:
            image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            image_embeds = image_outputs.pooler_output
            all_image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=all_image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, all_image_embeds)

        if pixel_values_videos is not None:
            video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True)
            video_embeds = video_outputs.pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                mm_token_type_ids=mm_token_type_ids,
            )

        if prefill_with_images:
            image_positions_per_sample, image_embeds_per_sample = _group_image_embeds_by_sample(
                input_ids,
                image_embeds,
                self.config.image_token_id,
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
                hidden_size=inputs_embeds.shape[-1],
            )
            if any(int(image_positions.numel()) > 0 for image_positions in image_positions_per_sample):
                cfg = model._visionzip_config
                inputs_embeds = inputs_embeds.clone()
                keep_indices_list = []
                kept_valid_lengths = []
                dropped_counts = []
                selection_traces = []
                valid_lengths = _compute_valid_lengths(attention_mask, input_ids.shape[0], input_ids.shape[1], input_ids.device)

                for batch_idx, (image_positions, sample_image_embeds) in enumerate(zip(image_positions_per_sample, image_embeds_per_sample)):
                    keep_mask = torch.ones(input_ids.shape[1], dtype=torch.bool, device=input_ids.device)
                    kept_valid_length = int(valid_lengths[batch_idx].item())
                    dropped = 0

                    if image_positions.numel() > 0 and sample_image_embeds.numel() > 0:
                        kept_rel, kept_embeds = _visionzip_select_tokens(
                            sample_image_embeds,
                            dominant_keep_ratio=cfg["dominant_keep_ratio"],
                            contextual_keep_ratio=cfg["contextual_keep_ratio"],
                        )
                        selected_abs_positions = image_positions[kept_rel]
                        inputs_embeds[batch_idx, selected_abs_positions] = kept_embeds.to(inputs_embeds.dtype)

                        keep_mask[image_positions] = False
                        keep_mask[selected_abs_positions] = True
                        dropped = int(image_positions.numel() - selected_abs_positions.numel())
                        kept_valid_length = int(valid_lengths[batch_idx].item()) - dropped

                        if bool(cfg.get("capture_trace", False)):
                            can_prune_mask = torch.zeros(input_ids.shape[1], dtype=torch.bool, device=input_ids.device)
                            can_prune_mask[image_positions] = True
                            drop_mask = torch.ones(image_positions.shape[0], dtype=torch.bool, device=input_ids.device)
                            drop_mask[kept_rel] = False
                            selection_traces.append(
                                _make_selection_trace(
                                    method_name="visionzip",
                                    layer_idx=0,
                                    seq_len=int(valid_lengths[batch_idx].item()),
                                    keep_ratio=float(kept_valid_length) / max(float(valid_lengths[batch_idx].item()), 1.0),
                                    candidate_positions=image_positions,
                                    can_prune_mask=can_prune_mask,
                                    keep_indices=torch.where(keep_mask)[0],
                                    drop_positions=image_positions[drop_mask],
                                    combined_scores=sample_image_embeds.norm(dim=-1),
                                    extra={
                                        "score_mode": "visionzip",
                                        "dominant_keep_ratio": float(cfg["dominant_keep_ratio"]),
                                        "contextual_keep_ratio": float(cfg["contextual_keep_ratio"]),
                                        "selected_abs_positions": selected_abs_positions,
                                    },
                                )
                            )
                    keep_indices_list.append(torch.where(keep_mask)[0])
                    kept_valid_lengths.append(kept_valid_length)
                    dropped_counts.append(dropped)

                keep_indices, keep_valid_mask = _build_left_padded_keep_indices(keep_indices_list)
                dropped_tensor = torch.tensor(dropped_counts, dtype=torch.long, device=input_ids.device).view(-1, 1)

                model._visionzip_active_keep_indices = keep_indices
                model._visionzip_active_keep_mask = keep_valid_mask
                model._visionzip_cache_length_offset = dropped_tensor
                model._sota_tracked_original_length = int(valid_lengths.sum().item())
                model._sota_tracked_pruned_length = int(sum(kept_valid_lengths))
                model._sota_prune_events += 1
                model._sota_last_trace = selection_traces if selection_traces else None

                inputs_embeds = _gather_sequence_with_padding(inputs_embeds, keep_indices, keep_valid_mask)
                attention_mask = _gather_attention_mask_with_padding(attention_mask, keep_indices, keep_valid_mask)
                position_ids = _gather_position_ids_with_padding(position_ids, keep_indices, keep_valid_mask)
                mm_token_type_ids = _gather_token_ids_with_padding(mm_token_type_ids, keep_indices, keep_valid_mask)
        elif past_key_values is not None:
            cache_length_offset = getattr(model, "_visionzip_cache_length_offset", 0)
            if torch.is_tensor(cache_length_offset):
                has_offset = bool(torch.any(cache_length_offset != 0).item())
            else:
                has_offset = bool(cache_length_offset)
            active_keep_indices = getattr(model, "_visionzip_active_keep_indices", None)
            if active_keep_indices is not None and attention_mask is not None:
                current_len = inputs_embeds.shape[1]
                decode_keep, decode_valid = _build_decode_keep_indices(
                    active_keep_indices,
                    int(attention_mask.shape[-1]),
                    int(current_len),
                    getattr(model, "_visionzip_active_keep_mask", None),
                )
                if attention_mask.ndim == 2 and attention_mask.shape[1] != decode_keep.shape[1]:
                    attention_mask = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                elif attention_mask.ndim == 4 and attention_mask.shape[-1] != decode_keep.shape[1]:
                    attention_mask = _gather_attention_mask_with_padding(attention_mask, decode_keep, decode_valid)
                decode_position_ids = _compute_decode_position_ids(
                    attention_mask,
                    current_len=current_len,
                    rope_deltas=getattr(self, "rope_deltas", None),
                    cache_length_offset=cache_length_offset,
                )
                if decode_position_ids is not None:
                    position_ids = decode_position_ids
                elif has_offset:
                    position_ids = _offset_position_ids(position_ids, cache_length_offset)
            elif has_offset:
                position_ids = _offset_position_ids(position_ids, cache_length_offset)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return Qwen3_5ModelOutputWithPast(
            **outputs,
            rope_deltas=self.rope_deltas,
        )

    qwen_model.forward = types.MethodType(visionzip_forward, qwen_model)


def apply_crop(model, keep_ratio=0.45):
    # Patch Qwen3.5-VL with a CROP-like prefill spatial cropping module
    assert hasattr(model, "model"), "Expected top-level multimodal model with `.model`."
    qwen_model = model.model

    if hasattr(model, "_crop_patched") and model._crop_patched:
        model._crop_config = {"keep_ratio": float(keep_ratio)}
        return

    model._crop_patched = True
    model._crop_config = {"keep_ratio": float(keep_ratio)}
    model._crop_active_keep_indices = None
    model._crop_cache_length_offset = 0
    model._sota_tracked_original_length = 0
    model._sota_tracked_pruned_length = 0
    model._sota_prune_events = 0

    orig_forward = qwen_model.forward
    llm = qwen_model.language_model

    def crop_forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, pixel_values=None, pixel_values_videos=None, image_grid_thw=None, video_grid_thw=None, mm_token_type_ids=None, **kwargs):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        prefill_with_images = (pixel_values is not None and input_ids is not None and past_key_values is None and inputs_embeds.shape[0] == 1)
        all_image_embeds = None

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw, return_dict=True).pooler_output
            all_image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=all_image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, all_image_embeds)

        if pixel_values_videos is not None:
            video_embeds = torch.cat(self.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True).pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)
        if position_ids is None:
            position_ids = self.compute_3d_position_ids(input_ids=input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, inputs_embeds=inputs_embeds, attention_mask=attention_mask, past_key_values=past_key_values, mm_token_type_ids=mm_token_type_ids)

        if prefill_with_images:
            image_positions = torch.where(input_ids[0] == self.config.image_token_id)[0]
            if image_positions.numel() > 0 and all_image_embeds is not None:
                cfg = model._crop_config
                keep_indices, kept_embeds = _crop_select_tokens(all_image_embeds, image_grid_thw, cfg["keep_ratio"])
                model._crop_active_keep_indices = keep_indices

                # Replace embeddings
                new_seq_len = inputs_embeds.shape[1] - all_image_embeds.shape[0] + kept_embeds.shape[0]
                new_embeds = torch.zeros(1, new_seq_len, inputs_embeds.shape[2], device=inputs_embeds.device, dtype=inputs_embeds.dtype)

                img_start = image_positions[0].item()
                img_end = image_positions[-1].item() + 1

                # Fill before
                new_embeds[0, :img_start] = inputs_embeds[0, :img_start]
                # Fill image
                new_embeds[0, img_start : img_start + kept_embeds.shape[0]] = kept_embeds
                # Fill after
                rem_start = img_start + kept_embeds.shape[0]
                new_embeds[0, rem_start:] = inputs_embeds[0, img_end:]
                inputs_embeds = new_embeds

                # Update pos / mask
                pos_inds = torch.cat([torch.arange(img_start, device=inputs_embeds.device), keep_indices + img_start, torch.arange(img_end, attention_mask.shape[1], device=inputs_embeds.device)], dim=0).unsqueeze(0)
                if position_ids is not None:
                    position_ids = _gather_position_ids(position_ids, pos_inds)
                if getattr(attention_mask, "shape", None) is not None:
                    attention_mask = _gather_bool_mask(attention_mask, pos_inds)

                input_ids = _gather_token_ids(input_ids, pos_inds)
                model._sota_tracked_original_length += attention_mask.shape[-1] - kept_embeds.shape[0] + all_image_embeds.shape[0]
                model._sota_tracked_pruned_length += attention_mask.shape[-1]
                model._sota_prune_events += 1

        outputs = self.language_model(input_ids=None if prefill_with_images else input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds if prefill_with_images else None, **kwargs)
        return outputs

    qwen_model.forward = types.MethodType(crop_forward, qwen_model)


def apply_spider(model, prune_layer_idx=3, keep_ratio=0.45, capture_trace=False):
    """Patch Qwen3.5-VL with a SPIDER-like sub-layer token rejection."""
    patch_qwen2vl_text_model_forward(
        model,
        [prune_layer_idx],
        [keep_ratio],
        "spider",
        method_config={"capture_trace": bool(capture_trace)},
    )


def apply_qacr_tf(
    model,
    prune_layer_idx=3,
    keep_ratio=0.45,
    query_tail_tokens=64,
    attn_weight=0.55,
    query_weight=0.30,
    energy_weight=0.15,
    score_mode="no_energy",
    query_gate_mode="auto",
    exec_backend="delete",
    anchor_ratio=0.60,
    contextual_ratio=0.20,
    coverage_rescue_ratio=0.10,
    layout_merge_mode="off",
    layout_merge_weight=0.0,
    layout_coverage_ratio=0.0,
    dataset_name="",
    use_true_visual_mask=False,
    capture_trace=False,
):
    """Training-free QACR-TF proxy: query-aware token scoring + single-layer pruning."""
    patch_qwen2vl_text_model_forward(
        model,
        [prune_layer_idx],
        [keep_ratio],
        "qacr_tf",
        method_config={
            "query_tail_tokens": int(query_tail_tokens),
            "attn_weight": float(attn_weight),
            "query_weight": float(query_weight),
            "energy_weight": float(energy_weight),
            "score_mode": str(score_mode),
            "query_gate_mode": str(query_gate_mode),
            "exec_backend": str(exec_backend),
            "anchor_ratio": float(anchor_ratio),
            "contextual_ratio": float(contextual_ratio),
            "coverage_rescue_ratio": float(coverage_rescue_ratio),
            "layout_merge_mode": str(layout_merge_mode),
            "layout_merge_weight": float(layout_merge_weight),
            "layout_coverage_ratio": float(layout_coverage_ratio),
            "dataset_name": str(dataset_name),
            "use_true_visual_mask": bool(use_true_visual_mask),
            "capture_trace": bool(capture_trace),
        },
    )
