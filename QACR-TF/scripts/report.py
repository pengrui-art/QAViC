"""Validate the released aggregate scores and compute equal-weight retention."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "gqa": ("GQA", 132062, "accuracy"),
    "vqav2": ("VQAv2", 194354, "vqa_accuracy"),
    "textvqa": ("TextVQA", 5000, "vqa_accuracy"),
    "chartqa": ("ChartQA", 2500, "relaxed_accuracy"),
    "docvqa": ("DocVQA", 5349, "anls"),
    "pope": ("POPE", 9000, "accuracy"),
    "mme": ("MME", 2374, "mme_score"),
}
BUDGETS = (0.30, 0.45, 0.68)
NAMES = {"qacr_tf": "QAViC", "visionzip": "VisionZip", "vispruner": "VisPruner", "fastv": "FastV"}
MODELS = {"4b": "Qwen3.5-4B", "08b": "Qwen3.5-0.8B"}


def read_scores(model):
    groups = {("original", 1.0): {}}
    groups.update({(m, b): {} for b in BUDGETS for m in NAMES})
    with (ROOT / "results" / f"{model}.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            group = groups[row["method"], float(row["budget"])]
            task, value = row["dataset"], float(row["score"])
            _, count, metric = TASKS[task]
            if task in group or int(row["samples"]) != count or row["metric"] != metric:
                raise ValueError(f"Duplicate or mismatched data: {row}")
            if not 0 < value <= (2800 if task == "mme" else 1):
                raise ValueError(f"Invalid score: {row}")
            group[task] = value
    for key, values in groups.items():
        if values.keys() != TASKS.keys():
            raise ValueError(f"Missing results for {key}: {TASKS.keys() - values.keys()}")
    return groups


def retention(groups, method, budget):
    full = groups["original", 1.0]
    return 100 * mean(groups[method, budget][task] / full[task] for task in TASKS)


def table(model):
    scores = read_scores(model)
    yield f"## {MODELS[model]}\n"
    yield "| Method | Target | " + " | ".join(t[0] for t in TASKS.values()) + " | Retention |"
    yield "|:---|" + "---:|" * (len(TASKS) + 2)
    for (method, budget), row in scores.items():
        values = [f"{row[t] * (1 if t == 'mme' else 100):.2f}" for t in TASKS]
        yield ("| " + NAMES.get(method, "Full") + f" | {budget:.0%} | " + " | ".join(values)
               + f" | {retention(scores, method, budget):.2f}% |")


if __name__ == "__main__":
    print("# Retrospective benchmark results\n")
    print("MME uses native points. All other tasks use a 0–100 scale. "
          "Retention averages seven ratios to the full model. "
          "See the [evaluation notes](../README.md#evaluation-protocol) for settings and limitations.")
    for model in MODELS:
        print()
        print(*table(model), sep="\n")
