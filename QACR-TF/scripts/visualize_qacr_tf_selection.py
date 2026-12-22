#!/usr/bin/env python3
"""Render QACR-TF token-selection traces as qualitative panels."""

import argparse
import json
import os
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qacr.data.vqa_dataset import VQADataset


DEFAULT_LOCAL_DATA_DIR = os.environ.get("LOCAL_DATA_DIR") or os.environ.get("DATA_DIR") or str((REPO_ROOT.parent / "data").resolve())


PANEL_WIDTH = 920
PANEL_IMAGE_HEIGHT = 260
PANEL_HEADER_HEIGHT = 180
PANEL_STRIP_HEIGHT = 70
PANEL_BAR_HEIGHT = 220
PANEL_TABLE_HEIGHT = 170
PANEL_MARGIN = 24
PANEL_GAP = 24
CANVAS_BG = (249, 248, 244)
TEXT_COLOR = (24, 24, 24)
SUBTEXT_COLOR = (90, 90, 90)
KEEP_COLOR = (41, 121, 255)
DROP_COLOR = (230, 74, 25)
CANDIDATE_COLOR = (210, 210, 210)
TAIL_COLOR = (255, 213, 79)
TRUE_VISUAL_COLOR = (0, 151, 136)
BAR_BG = (236, 236, 236)


def _load_font(size: int):
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_TITLE = _load_font(28)
FONT_SUBTITLE = _load_font(20)
FONT_BODY = _load_font(17)
FONT_MONO = _load_font(16)


def _load_trace(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["_trace_json_path"] = str(path.resolve())
    return payload


def _load_preview_image(payload: dict):
    preview_path = payload.get("image_preview_file")
    if not preview_path:
        return None
    path = Path(preview_path)
    trace_path = payload.get("_trace_json_path")
    candidates = []
    if path.is_absolute():
        candidates.append(path)
        if trace_path:
            candidates.append(Path(trace_path).parent / path.name)
    else:
        if trace_path:
            candidates.append((Path(trace_path).parent / path).resolve())
        candidates.append((REPO_ROOT / path).resolve())
        candidates.append(path.resolve())

    for candidate in candidates:
        if candidate.exists():
            path = candidate
            break
    else:
        return None
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def _find_sample_image(dataset_name: str, sample_id: str, local_data_dir: str):
    dataset = VQADataset(
        dataset_name=dataset_name,
        split="eval",
        streaming=False,
        local_dir=local_data_dir,
    )
    for sample in dataset:
        if str(sample.get("sample_id")) == str(sample_id):
            image = sample.get("image")
            if image is not None:
                return image.convert("RGB")
            images = sample.get("images") or []
            if images:
                return images[0].convert("RGB")
    return None


def _draw_wrapped_text(draw, text, xy, font, fill, width_chars, line_spacing=4):
    x, y = xy
    lines = []
    for raw_line in str(text).splitlines():
        wrapped = textwrap.wrap(raw_line, width=width_chars) or [""]
        lines.extend(wrapped)
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + line_spacing
    return y


def _top_positions(trace: dict, top_k: int = 8):
    positions = trace.get("candidate_positions") or []
    scores = trace.get("combined_scores") or []
    pairs = sorted(zip(positions, scores), key=lambda item: item[1], reverse=True)
    return pairs[:top_k]


def _render_panel(draw, image, panel_box, panel_title, payload: dict):
    left, top, right, bottom = panel_box
    trace = payload.get("trace") or {}
    dataset = payload.get("dataset", "unknown")
    sample_id = payload.get("sample_id", "unknown")
    method = payload.get("method", "unknown")
    question = payload.get("question", "")
    pred = payload.get("pred", "")
    gt = payload.get("gt", "")
    acc = payload.get("acc", 0.0)

    draw.rounded_rectangle(panel_box, radius=24, fill=(255, 255, 255), outline=(225, 225, 225))

    content_left = left + PANEL_MARGIN
    content_right = right - PANEL_MARGIN
    y = top + PANEL_MARGIN

    draw.text((content_left, y), panel_title, font=FONT_TITLE, fill=TEXT_COLOR)
    y += 40
    draw.text(
        (content_left, y),
        f"{method} | {dataset} | sample_id={sample_id} | acc={acc:.2f}",
        font=FONT_SUBTITLE,
        fill=SUBTEXT_COLOR,
    )
    y += 34
    y = _draw_wrapped_text(draw, f"Q: {question}", (content_left, y), FONT_BODY, TEXT_COLOR, width_chars=56)
    y = _draw_wrapped_text(draw, f"GT: {gt}", (content_left, y + 4), FONT_BODY, SUBTEXT_COLOR, width_chars=56)
    y = _draw_wrapped_text(draw, f"Pred: {pred}", (content_left, y + 2), FONT_BODY, SUBTEXT_COLOR, width_chars=56)
    y += 10

    if image is not None:
        framed = ImageOps.contain(image, (content_right - content_left, PANEL_IMAGE_HEIGHT))
        image_x = content_left + ((content_right - content_left) - framed.width) // 2
        image_y = y
        draw.bitmap((0, 0), Image.new("1", (1, 1)))  # no-op to keep PIL happy on some systems
        return_image = (framed, image_x, image_y)
    else:
        draw.rounded_rectangle(
            (content_left, y, content_right, y + PANEL_IMAGE_HEIGHT),
            radius=18,
            fill=(245, 245, 245),
            outline=(228, 228, 228),
        )
        draw.text((content_left + 18, y + 18), "Image unavailable", font=FONT_SUBTITLE, fill=SUBTEXT_COLOR)
        return_image = None
    y += PANEL_IMAGE_HEIGHT + 18

    seq_len = int(trace.get("seq_len", 0) or 0)
    keep_indices = set(trace.get("keep_indices") or [])
    drop_positions = set(trace.get("drop_positions") or [])
    can_prune_mask = trace.get("can_prune_mask") or []
    candidate_positions = trace.get("candidate_positions") or []
    combined_scores = trace.get("combined_scores") or []
    true_visual_positions = set(trace.get("true_visual_positions") or [])
    tail_start = int(trace.get("tail_window_start", seq_len))
    tail_end = int(trace.get("tail_window_end", seq_len))

    draw.text((content_left, y), "Sequence Strip", font=FONT_SUBTITLE, fill=TEXT_COLOR)
    y += 30
    strip_top = y
    strip_bottom = y + PANEL_STRIP_HEIGHT
    draw.rounded_rectangle((content_left, strip_top, content_right, strip_bottom), radius=14, fill=BAR_BG)
    strip_width = max(1, content_right - content_left)
    if seq_len > 0:
        for pos in range(seq_len):
            x0 = content_left + int(strip_width * pos / seq_len)
            x1 = content_left + int(strip_width * (pos + 1) / seq_len)
            color = None
            if tail_start <= pos < tail_end:
                color = TAIL_COLOR
            if pos < len(can_prune_mask) and can_prune_mask[pos]:
                color = CANDIDATE_COLOR
            if pos in true_visual_positions:
                color = TRUE_VISUAL_COLOR
            if pos in keep_indices and pos in candidate_positions:
                color = KEEP_COLOR
            if pos in drop_positions:
                color = DROP_COLOR
            if color is not None:
                draw.rectangle((x0, strip_top, max(x0 + 1, x1), strip_bottom), fill=color)
    draw.text((content_left, strip_bottom + 4), f"seq_len={seq_len}", font=FONT_MONO, fill=SUBTEXT_COLOR)
    y = strip_bottom + 28

    draw.text((content_left, y), "Candidate Scores", font=FONT_SUBTITLE, fill=TEXT_COLOR)
    y += 30
    bar_top = y
    bar_bottom = y + PANEL_BAR_HEIGHT
    draw.rounded_rectangle((content_left, bar_top, content_right, bar_bottom), radius=14, fill=BAR_BG)
    if candidate_positions and combined_scores:
        bar_width = max(1, content_right - content_left)
        min_score = min(combined_scores)
        max_score = max(combined_scores)
        score_span = max(max_score - min_score, 1e-6)
        for idx, (pos, score) in enumerate(zip(candidate_positions, combined_scores)):
            x0 = content_left + int(bar_width * idx / len(candidate_positions))
            x1 = content_left + int(bar_width * (idx + 1) / len(candidate_positions))
            norm_score = (score - min_score) / score_span
            height = int(norm_score * (PANEL_BAR_HEIGHT - 18))
            y0 = bar_bottom - height
            color = KEEP_COLOR if pos in keep_indices else DROP_COLOR if pos in drop_positions else CANDIDATE_COLOR
            draw.rectangle((x0, min(y0, bar_bottom), max(x0 + 1, x1), bar_bottom), fill=color)
    draw.text(
        (content_left, bar_bottom + 4),
        f"keep={len([p for p in candidate_positions if p in keep_indices])} drop={len(drop_positions)} candidates={len(candidate_positions)}",
        font=FONT_MONO,
        fill=SUBTEXT_COLOR,
    )
    y = bar_bottom + 30

    draw.text((content_left, y), "Top Kept Candidate Positions", font=FONT_SUBTITLE, fill=TEXT_COLOR)
    y += 30
    top_pairs = _top_positions(trace, top_k=8)
    table_lines = []
    kept_only = [(p, s) for p, s in top_pairs if p in keep_indices]
    dropped_only = [(p, s) for p, s in top_pairs if p in drop_positions]
    table_lines.append("Kept: " + (", ".join(f"{p}:{s:.3f}" for p, s in kept_only) if kept_only else "--"))
    table_lines.append("Dropped: " + (", ".join(f"{p}:{s:.3f}" for p, s in dropped_only) if dropped_only else "--"))
    if any(k in trace for k in ("resolved_attn_weight", "resolved_query_weight", "resolved_energy_weight")):
        table_lines.append(
            "Weights: "
            + f"a={trace.get('resolved_attn_weight', 0.0):.2f} "
            + f"q={trace.get('resolved_query_weight', 0.0):.2f} "
            + f"e={trace.get('resolved_energy_weight', 0.0):.2f}"
        )
    table_lines.append(
        f"Mode={trace.get('score_mode', method)} tail={trace.get('query_tail_tokens', 0)}"
    )
    for line in table_lines:
        draw.text((content_left, y), line, font=FONT_MONO, fill=TEXT_COLOR)
        y += FONT_MONO.size + 6

    return return_image


def _compose_panels(payload_a: dict, payload_b: dict | None, image_a, image_b, output_path: Path):
    panel_count = 2 if payload_b is not None else 1
    canvas_width = PANEL_MARGIN + panel_count * PANEL_WIDTH + (panel_count - 1) * PANEL_GAP + PANEL_MARGIN
    panel_height = (
        PANEL_MARGIN
        + PANEL_HEADER_HEIGHT
        + PANEL_IMAGE_HEIGHT
        + PANEL_STRIP_HEIGHT
        + PANEL_BAR_HEIGHT
        + PANEL_TABLE_HEIGHT
        + 180
    )
    canvas_height = panel_height
    canvas = Image.new("RGB", (canvas_width, canvas_height), CANVAS_BG)
    draw = ImageDraw.Draw(canvas)

    panel_boxes = []
    current_left = PANEL_MARGIN
    for _ in range(panel_count):
        panel_boxes.append((current_left, PANEL_MARGIN, current_left + PANEL_WIDTH, canvas_height - PANEL_MARGIN))
        current_left += PANEL_WIDTH + PANEL_GAP

    image_specs = []
    title_a = f"Selection A ({payload_a.get('method', 'unknown')})"
    image_specs.append(_render_panel(draw, image_a, panel_boxes[0], title_a, payload_a))
    if payload_b is not None:
        title_b = f"Selection B ({payload_b.get('method', 'unknown')})"
        image_specs.append(_render_panel(draw, image_b, panel_boxes[1], title_b, payload_b))

    for spec in image_specs:
        if spec is None:
            continue
        framed, image_x, image_y = spec
        canvas.paste(framed, (image_x, image_y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-json-a", type=str, required=True, help="First dumped QACR-TF trace json.")
    parser.add_argument("--trace-json-b", type=str, default="", help="Optional second dumped QACR-TF trace json.")
    parser.add_argument("--output", type=str, required=True, help="Output PNG path.")
    parser.add_argument("--local-data-dir", type=str, default=DEFAULT_LOCAL_DATA_DIR, help="Dataset root used to reload source images.")
    parser.add_argument("--no-load-image", action="store_true", help="Skip loading source images from the dataset.")
    args = parser.parse_args()

    payload_a = _load_trace(Path(args.trace_json_a))
    payload_b = _load_trace(Path(args.trace_json_b)) if args.trace_json_b else None

    image_a = None
    image_b = None
    if not args.no_load_image:
        image_a = _load_preview_image(payload_a)
        if image_a is None:
            try:
                image_a = _find_sample_image(payload_a["dataset"], str(payload_a["sample_id"]), args.local_data_dir)
            except Exception:
                image_a = None
        if payload_b is not None:
            image_b = _load_preview_image(payload_b)
            if image_b is None:
                try:
                    image_b = _find_sample_image(payload_b["dataset"], str(payload_b["sample_id"]), args.local_data_dir)
                except Exception:
                    image_b = None

    _compose_panels(payload_a, payload_b, image_a, image_b, Path(args.output))


if __name__ == "__main__":
    main()
