"""Benchmark prompts and collation shared by all evaluation methods."""

from PIL import Image
from qwen_vl_utils import process_vision_info


def build_eval_system_prompt(
    dataset_name: str,
    textvqa_prompt_mode: str = "v2",
    official_eval: bool = False,
) -> str:
    base = (
        "Output only the final answer span. "
        "Do not include reasoning, role labels, the question text, or extra explanation. "
        "Do not rewrite the answer into a sentence."
    )
    if official_eval:
        if dataset_name == "docvqa":
            return "Answer using only the exact text span from the document."
        if dataset_name == "textvqa":
            return "Answer the question using a single word or short phrase from the image when needed."
        if dataset_name == "chartqa":
            return "Answer using only the final value, word, or short phrase."
        if dataset_name in {"vqav2", "gqa"}:
            return (
                "Answer with only a single word, number, or short phrase. "
                "For counting questions, output only the number. "
                "For yes/no questions, output only yes or no."
            )
        if dataset_name in {"pope", "mme"}:
            return "Answer with only yes or no."
        if dataset_name in {"mmmu", "mmbench"}:
            return "Answer with only the final answer. For multiple-choice questions, answer with only the option letter."
        return "Answer using only the final answer."
    if dataset_name == "docvqa":
        return (
            "Answer using only the short final answer. "
            "Do not include reasoning, role labels, or extra explanation. "
            "For document questions, copy the exact answer span from the page whenever possible. "
            "Preserve capitalization, decimals, dates, currency, separators, and punctuation exactly."
        )
    if dataset_name == "textvqa":
        if textvqa_prompt_mode == "relaxed":
            return (
                base
                + " For scene-text questions, return the shortest correct answer text. "
                + "Copy visible text exactly when the question asks about the text itself. "
                + "Answer yes or no only for yes/no questions."
            )
        if textvqa_prompt_mode == "shortspan":
            return (
                base
                + " For scene-text questions, return the minimal visible text span that fully answers the question. "
                + "Preserve capitalization, digits, and punctuation when they are part of the answer. "
                + "Answer yes or no only for yes/no questions."
            )
        if textvqa_prompt_mode == "hybrid":
            return (
                base
                + " For scene-text questions, use exact copying for numbers, times, codes, and direct reading questions. "
                + "For brand, place, or sign questions, return the shortest answer span instead of a longer phrase. "
                + "Answer yes or no only for yes/no questions."
            )
        return (
            base
            + " For scene-text questions, copy the visible answer text exactly when possible. "
            + "Preserve capitalization and punctuation when they are part of the visible answer. "
            + "Answer yes or no only for yes/no questions."
        )
    if dataset_name == "chartqa":
        return (
            base
            + " For chart questions, answer with a single word, number, or short phrase. "
            + "If the answer is numeric, return only the final value and keep a percent sign only when needed."
        )
    if dataset_name in {"pope", "mme"}:
        return base + " Answer with only yes or no."
    if dataset_name in {"mmmu", "mmbench"}:
        return base + " For multiple-choice questions, answer with only the option letter."
    return base


def build_prompt_question(
    question: str,
    sample: dict,
    dataset_name: str,
    textvqa_prompt_mode: str = "v2",
    official_eval: bool = False,
) -> str:
    options = sample.get("options")
    question_type = str(sample.get("question_type", "open"))
    q = question.lower().strip()
    if official_eval:
        if question_type == "multiple-choice" and options:
            option_lines = [f"{key}. {value}" for key, value in options.items()]
            return (
                f"{question}\nOptions:\n" + "\n".join(option_lines) + "\nAnswer with only the option letter."
            )
        if dataset_name in {"pope", "mme"}:
            return f"{question}\nAnswer with only yes or no."
        if dataset_name in {"vqav2", "gqa"}:
            return (
                f"{question}\n"
                "Answer with only the final short answer. "
                "If the answer is a count, return only the number. "
                "If the answer is yes/no, return only yes or no."
            )
        if dataset_name == "textvqa":
            return (
                f"{question}\n"
                "Answer with only the final short answer text. "
                "Do not describe the image or write a sentence."
            )
        if dataset_name == "docvqa":
            return (
                f"{question}\n"
                "Answer with only the exact answer span from the document."
            )
        if dataset_name == "chartqa":
            return (
                f"{question}\n"
                "Answer with only the final value, word, or short phrase."
            )
        return question
    if question_type == "multiple-choice" and options:
        option_lines = [f"{key}. {value}" for key, value in options.items()]
        return (
            f"{question}\nOptions:\n" + "\n".join(option_lines) + "\nAnswer with only the option letter."
        )
    if dataset_name in {"pope", "mme"}:
        return f"{question}\nAnswer with only yes or no."
    if dataset_name == "chartqa":
        hint = (
            "Read the chart carefully and return only the final answer. "
            "Do not explain your reasoning."
        )
        if any(k in q for k in ["how many", "what number", "how much", "what percent", "what percentage", "value", "total"]):
            hint += " If the answer is numeric, return only the number or percentage."
        else:
            hint += " Keep the answer to a single word or short phrase."
        return f"{question}\n{hint}"
    if dataset_name == "docvqa":
        hint = "Return only the exact answer text from the document."
        if q.startswith("who") or "name of" in q or "to whom" in q:
            hint += " If the answer is a person or organization, copy the full name, including initials and punctuation."
        elif any(k in q for k in ["what time", "which time", "when", "date"]):
            hint += " Copy the exact time or date string, including separators and am/pm."
        elif any(k in q for k in ["how many", "what number", "how much", "what amount", "value", "total amount", "year"]):
            hint += " Copy the exact number, decimals, currency symbols, and units if present."
        elif any(k in q for k in ["website", "web site", "online address", "url", "email", "e-mail"]):
            hint += " Copy the full website or email address exactly."
        elif "address" in q:
            hint += " Copy the full address exactly, including commas and periods."
        return (
            f"{question}\n"
            f"{hint} Keep punctuation exactly if it appears in the document."
        )
    if dataset_name == "textvqa":
        hint = (
            "Read the visible text carefully and return only the answer text. "
            "Do not repeat the question. Do not describe the image."
        )
        if textvqa_prompt_mode == "relaxed":
            hint = (
                "Read the image carefully and return the shortest correct answer. "
                "Use visible text when needed, but avoid extra surrounding words."
            )
        elif textvqa_prompt_mode == "shortspan":
            hint = (
                "Read the visible text carefully and return the minimal answer span. "
                "Do not include extra surrounding words."
            )
        elif textvqa_prompt_mode == "hybrid":
            hint = (
                "Read the visible text carefully and return only the needed answer span. "
                "Keep exact numbers, times, codes, and prices, but avoid extra surrounding words for names, brands, and places."
            )
        if q.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ", "should ", "would ", "will ", "has ", "have ", "had ")):
            hint += " Answer with only yes or no."
        if any(k in q for k in ["how many", "what number", "how much", "price", "what time"]):
            hint += " If the answer is numeric, copy the full number exactly."
        elif q.startswith("who") or "brand" in q or "what does" in q or "name" in q or "store" in q:
            hint += " Copy only the visible text span exactly as written, not a sentence."
        elif "what month" in q:
            hint += " If the image shows an abbreviated month, you may answer with the full month name."
        elif "what state" in q:
            hint += " Return only the state name, not the full sentence around it."
        if textvqa_prompt_mode in {"shortspan", "hybrid"}:
            if "what does" in q or "brand" in q or "where" in q or "name" in q or "store" in q:
                hint += " Prefer the shortest span that directly answers the question."
        if textvqa_prompt_mode == "relaxed":
            hint += " Prefer a short direct answer over copying a whole phrase."
        return (
            f"{question}\n"
            f"{hint} Do not paraphrase."
        )
    return question


def eval_collate_fn(
    batch,
    processor,
    dataset_name="vqav2",
    system_prompt=None,
    textvqa_prompt_mode="v2",
    official_eval=False,
    enable_thinking=False,
    include_preview_images=False,
):
    """Collate for evaluation (generation). Only includes User message."""
    if system_prompt is None:
        system_prompt = build_eval_system_prompt(
            dataset_name,
            textvqa_prompt_mode=textvqa_prompt_mode,
            official_eval=official_eval,
        )

    images = []
    texts = []
    answers = []
    answer_lists = []
    questions = []
    ocr_tokens_batch = []
    sample_ids = []
    question_types = []
    metadata_batch = []
    options_batch = []
    image_sizes_batch = []
    preview_images_batch = []

    # Optional image transform for low_res baseline
    image_transform = getattr(processor, "_custom_image_transform", None)

    for sample in batch:
        sample_images = sample.get("images") or [sample["image"]]
        processed_images = []
        image_sizes = []
        for image in sample_images:
            if image_transform is not None:
                image = image_transform(image)
            processed_images.append(image)
            if isinstance(image, Image.Image):
                image_sizes.append([int(image.width), int(image.height)])
            else:
                image_sizes.append(None)

        question = sample["question"]
        answer = sample["answer"]
        answer_list = sample.get("answers", [answer])
        prompt_question = build_prompt_question(
            question,
            sample,
            dataset_name,
            textvqa_prompt_mode=textvqa_prompt_mode,
            official_eval=official_eval,
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": (
                    [{"type": "image", "image": image} for image in processed_images]
                    + [{"type": "text", "text": prompt_question}]
                ),
            },
        ]

        try:
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text)
        images.append(processed_images)
        answers.append(answer)
        answer_lists.append(answer_list)
        questions.append(question)
        ocr_tokens_batch.append(sample.get("ocr_tokens", []))
        sample_ids.append(sample.get("sample_id"))
        question_types.append(sample.get("question_type"))
        metadata_batch.append(sample.get("metadata", {}))
        options_batch.append(sample.get("options"))
        image_sizes_batch.append(image_sizes)
        if include_preview_images:
            preview_image = None
            if processed_images:
                first_image = processed_images[0]
                if isinstance(first_image, Image.Image):
                    preview_image = first_image.convert("RGB").copy()
            preview_images_batch.append(preview_image)

    messages_for_vision = []
    for image_list in images:
        messages_for_vision.append(
            [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image", "image": img} for img in image_list]
                        + [{"type": "text", "text": "placeholder"}]
                    ),
                }
            ]
        )
    all_image_inputs = []
    for msg_list in messages_for_vision:
        img_in, _ = process_vision_info(msg_list)
        all_image_inputs.extend(img_in)

    inputs = processor(
        text=texts,
        images=all_image_inputs,
        return_tensors="pt",
        padding=True,
    )

    inputs["_answers"] = answers
    inputs["_answer_lists"] = answer_lists
    inputs["_questions"] = questions
    inputs["_ocr_tokens"] = ocr_tokens_batch
    inputs["_sample_ids"] = sample_ids
    inputs["_question_types"] = question_types
    inputs["_metadata"] = metadata_batch
    inputs["_options"] = options_batch
    inputs["_image_sizes"] = image_sizes_batch
    if include_preview_images:
        inputs["_preview_images"] = preview_images_batch
    return dict(inputs)
