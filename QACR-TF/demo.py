"""Ask Qwen3.5-4B about one image, recording the selected image tokens."""
import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from qacr.external_sota_patch import apply_qacr_tf
from scripts.prompts import eval_collate_fn


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--image", type=Path, default=Path(__file__).parent / "assets/workshop.png")
    parser.add_argument("--question", action="append", help="Repeat for multiple questions.")
    parser.add_argument("--keep", type=float, default=0.30)
    parser.add_argument("--output", type=Path, help="Save answers and zero-based image token indices.")
    parser.add_argument("--scores", type=Path, help="Save each token's normalized signals and score as CSV.")
    args = parser.parse_args()
    if not 0 < args.keep < 1:
        parser.error("--keep must lie strictly between 0 and 1")
    questions = args.question or ["What number is on the car?", "How many pencils are in the mug?"]
    image = Image.open(args.image).convert("RGB")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.float16, device_map="cuda:0"
    ).eval()
    if len(model.model.language_model.layers) != 32:
        parser.error("This demo uses the 32-layer Qwen3.5-4B configuration.")
    apply_qacr_tf(model, prune_layer_idx=19, keep_ratio=args.keep,
                  score_mode="adaptive_no_energy_v2", query_gate_mode="v2",
                  use_true_visual_mask=True, capture_trace=True)
    records = []
    scores = []
    merge = processor.image_processor.merge_size
    for question in questions:
        batch = eval_collate_fn(
            [{"image": image, "question": question, "answer": ""}],
            processor, dataset_name="chartqa", official_eval=True,
        )
        inputs = {k: v.to(model.device) for k, v in batch.items() if not k.startswith("_")}
        visual = torch.where(inputs["mm_token_type_ids"][0] == 1)[0].cpu().tolist()
        _, height, width = inputs["image_grid_thw"][0].tolist()
        grid = [height // merge, width // merge]
        model._sota_last_trace = None
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=32)
        answer = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        trace = model._sota_last_trace[0]
        if trace["candidate_positions"].tolist() != visual:
            raise RuntimeError("Candidate mask does not match the image positions.")
        kept = set(trace["keep_indices"].tolist())
        selected = [i for i, pos in enumerate(visual) if pos in kept]
        print(f"{question}  {answer}  ({len(selected)}/{len(visual)} image tokens kept)")
        if args.scores:
            for i, (attn, query, score) in enumerate(zip(
                trace["attn_norm"].tolist(), trace["query_norm"].tolist(),
                trace["combined_scores"].tolist(), strict=True
            )):
                scores.append((len(records), i, attn, query, trace["query_gate"].item(),
                               trace["resolved_attn_weight"], trace["resolved_query_weight"], score))
        records.append(dict(question=question, answer=answer, shape=grid, tokens=len(visual), selected=selected))
    if args.scores:
        with args.scores.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("question_id", "token", "attention", "similarity", "gate",
                             "attention_weight", "similarity_weight", "score"))
            writer.writerows(scores)
    if args.output:
        args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
