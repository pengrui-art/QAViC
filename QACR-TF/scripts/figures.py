"""Render the original demo input and README charts from released data."""
import json

import matplotlib.pyplot as plt

from report import BUDGETS, MODELS, NAMES, ROOT, read_scores, retention

INK, TEAL = "#102842", "#007C77"


def months(ax):
    values = [16, 27, 42, 19, 34, 23]
    bars = ax.bar("Jan Feb Mar Apr May Jun".split(), values, color=TEAL, width=0.63)
    ax.bar_label(bars, color=INK, fontsize=15, fontweight="bold", padding=4)
    ax.set_ylim(0, 52)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelsize=14, colors=INK, pad=6)
    ax.spines[:].set_visible(False)
    ax.axhline(0, color=INK, linewidth=1)


def selection():
    pair = json.loads((ROOT / "results/demo.json").read_text())
    sets = [set(row["selected"]) for row in pair]
    shared = sets[0] & sets[1]
    fig = plt.figure(figsize=(14, 4.65))
    fig.text(.035, .875, "One chart, two questions", fontsize=23, weight="bold", color=INK)
    fig.text(.963, .88, "Qwen3.5-4B   /   Layer 19   /   30% kept", fontsize=14,
             color="#445B72", ha="right")
    fig.text(.035, .718, "Input chart", color=INK, fontsize=15, weight="bold")
    ax = fig.add_axes([.033, .235, .267, .438])
    months(ax)
    fig.text(.035, .082, f"{len(shared)} tokens kept for both questions", fontsize=13, color=INK)
    for i, (row, selected, color) in enumerate(zip(pair, sets, [TEAL, "#C45717"])):
        left = .351 + i * .325
        fig.text(left, .718, row["question"], fontsize=14, color=INK, weight="bold")
        h, w = row["shape"]
        ax = fig.add_axes([left, .193, .285, .476])
        ax.set_axis_off()
        ax.set_aspect("equal")
        for j in range(w * h):
            c = color if j in selected - shared else INK if j in shared else "#E6EDF3"
            ax.add_patch(plt.Rectangle((j % w, j // w), .86, .86, color=c, linewidth=0))
        ax.set(xlim=(0, w), ylim=(h, 0))
        fig.text(left, .082, f"Answer   {row['answer']}", color=color, fontsize=15, weight="bold")
        fig.text(left + .285, .084, f"{len(selected - shared)} unique tokens", ha="right",
                 fontsize=13, color=color)
    fig.savefig(ROOT / "assets/selection.png", dpi=155)


def comparison():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, bottom=.19, top=.74, wspace=.15)
    colors = [TEAL, "#4862AE", "#AD548B", "#B36A15"]
    for ax, model in zip(axes, MODELS):
        groups = read_scores(model)
        ax.set_title(MODELS[model], color=INK, weight="bold", pad=12, fontsize=15)
        ax.set(xlim=(.26, .72), ylim=(50, 106), yticks=range(50, 101, 10))
        ax.set_xticks(BUDGETS, [f"{b:.0%}" for b in BUDGETS])
        ax.tick_params(length=0, pad=7, labelsize=12, colors=INK)
        ax.grid(axis="y", color="#E0E6EF")
        ax.spines[:].set_visible(False)
        for method, color, marker in zip(NAMES, colors, ["o", "s", "^", "D"]):
            scores = [retention(groups, method, b) for b in BUDGETS]
            main = method == "qacr_tf"
            ax.plot(BUDGETS, scores, marker=marker, color=color, label=NAMES[method],
                    linewidth=3.4 if main else 1.9, markersize=8 if main else 6, zorder=5 if main else 3)
            if main:
                for b, score in zip(BUDGETS, scores):
                    ax.text(b, score + 2.2, f"{score:.1f}", ha="center", color=color,
                            weight="bold", fontsize=12)
    axes[0].set_ylabel("Score retention (%)", color=INK, labelpad=10, fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               fontsize=13, frameon=False, labelcolor=INK)
    fig.supxlabel("Target keep ratio", y=.04, fontsize=13, color=INK)
    fig.savefig(ROOT / "assets/retention.png", dpi=160)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6.4, 3.84))
    months(ax)
    fig.savefig(ROOT / "assets/months.png", dpi=150)
    selection()
    comparison()
