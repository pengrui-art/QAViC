"""Render the QAViC paper figures from recorded model outputs and task scores."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from report import BUDGETS, MODELS, NAMES, ROOT, TASKS, read_scores, retention

INK, MUTED, GRID = "#172339", "#465568", "#D3DAE3"
RED, BLUE, GREEN = "#C23429", "#235ABE", "#008575"
PAPER = {"color": INK, "family": "STIXGeneral", "weight": "bold"}
ASSETS = ROOT / "assets"


def export(fig, name, pdf_dir):
    fig.savefig(ASSETS / f"{name}.png", dpi=200)
    if pdf_dir:
        pdf_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_dir / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def load_trace():
    pair = json.loads((ROOT / "results/demo.json").read_text())
    rows = np.genfromtxt(ROOT / "results/scores.csv", names=True, delimiter=",")
    if len(pair) != 2 or pair[0]["shape"] != pair[1]["shape"]:
        raise ValueError("The figure requires two prompts on the same image grid.")
    masks, data = [], []
    for index, item in enumerate(pair):
        d = rows[rows["question_id"] == index]
        n = item["tokens"]
        np.testing.assert_array_equal(d["token"], np.arange(n))
        np.testing.assert_allclose(d["attention_weight"] * d["attention"]
                                   + d["similarity_weight"] * d["gate"] * d["similarity"],
                                   d["score"], atol=1e-6)
        k = int(.30 * n)
        np.testing.assert_array_equal(np.sort(np.argsort(d["score"])[-k:]), item["selected"])
        mask = np.zeros(n, dtype=bool)
        mask[item["selected"]] = True
        masks.append(mask.reshape(item["shape"]))
        data.append(d)
    return pair, masks, data


def selection(pair, masks):
    """Plot categorical selections on the original image's token grid."""
    fig = plt.figure(figsize=(12, 4.23))
    image = plt.imread(ASSETS / "workshop.png")
    shared = masks[0] & masks[1]
    titles = ["(a)  Visual input", "(b)  Number recognition", "(c)  Object counting"]
    for i, title in enumerate(titles):
        x, w = .017 + i * .326, .314
        center = x + w / 2
        fig.text(center, .91, title, **PAPER, fontsize=16, ha="center")
        ax = fig.add_axes([x, .288, w, w * 12 / 4.23 * 2/3])
        ax.axis("off")
        h, cols = shared.shape
        if not i:
            ax.imshow(image, extent=(0, cols, h, 0), interpolation="lanczos")
        if i:
            row, mask = pair[i - 1], masks[i - 1]
            color = [RED, BLUE][i - 1]
            # Luminance provides a neutral spatial reference for categorically colored tokens.
            ax.imshow(image[..., :3] @ [0.2126, 0.7152, 0.0722], extent=(0, cols, h, 0),
                      cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            layer = np.where(shared, 1, np.where(mask, 2, 0))
            ax.imshow(layer, extent=(0, cols, h, 0), interpolation="nearest",
                      cmap=ListedColormap(["#FFFFFF9E", "#334867A8",
                                           "#FF3215" if i == 1 else "#0071FF"]))
            fig.text(center, .218, row["question"], ha="center", fontsize=12.1, color=INK)
            fig.text(center, .130, f"Answer   {row['answer']}", ha="center",
                     fontsize=15, fontweight="bold", color=color)
        else:
            fig.text(center, .218, f"{cols} × {h} grid   ·   {shared.size:,} image tokens",
                     ha="center", color=INK, fontsize=12.1)
            fig.text(center, .130, f"{masks[0].sum()} kept per question", ha="center",
                     color=INK, fontsize=13, weight="bold")
    unique = [int((m & ~shared).sum()) for m in masks]
    legend = [Patch(color=c, label=l) for c, l in [
        ("#FF3215", f"Only (b)   {unique[0]}"), ("#0071FF", f"Only (c)   {unique[1]}"),
        ("#455367", f"Shared   {shared.sum()}"), ("#DEE3E9", "Dropped")]]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .002),
               handlelength=1, handletextpad=.5, columnspacing=2.2, fontsize=11.5, ncol=4)
    return fig


def scoring(masks, data):
    """Trace the first question through the two normalized signals and threshold."""
    fig = plt.figure(figsize=(12, 3.76))
    d, kept = data[0], masks[0].ravel()
    a, q = d["attention"], d["similarity"]
    alpha, beta, gate = [d[key][0] for key in ("attention_weight", "similarity_weight", "gate")]
    threshold = d["score"][kept].min()
    for i, (signal, title) in enumerate([(a, "(a)  Attention proxy"), (q, "(b)  Query similarity")]):
        x = .02 + i * .306
        ax = fig.add_axes([x, .24, .287, .61])
        ax.axis("off")
        im = ax.imshow(signal.reshape(masks[0].shape), interpolation="nearest",
                       cmap="magma", vmin=0, vmax=1)
        fig.text(x + .1435, .894, title, ha="center", fontsize=16, **PAPER)
    cb = fig.colorbar(im, cax=fig.add_axes([.120, .155, .39, .037]),
                      orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=11, pad=3)
    ax = fig.add_axes([.701, .19, .276, .65])
    fig.text(.83, .894, "(c)  Selection boundary", ha="center", fontsize=16, **PAPER)
    for mask, label, color in [(~kept, "Dropped", "#AAB6C6"), (kept, "Kept", RED)]:
        ax.scatter(a[mask], q[mask], c=color, s=8, alpha=.66, linewidths=0, label=label)
    y = np.array([0., 1.])
    ax.plot((threshold - beta * gate * y) / alpha, y, color=INK, lw=1.5, ls="--")
    ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xticks=[0,.5,1], yticks=[0,.5,1])
    ax.set_xlabel("Attention proxy", fontsize=12, labelpad=1)
    ax.set_ylabel("Query similarity", fontsize=12, labelpad=2)
    ax.tick_params(length=3, labelsize=10)
    ax.legend(loc="lower right", markerscale=2.2, fontsize=10, handletextpad=.2,
              borderpad=.12, labelspacing=.18)
    return fig


def comparison():
    fig = plt.figure(figsize=(12, 6.55))
    styles = [(RED, "o", "-"), (BLUE, "s", "--"), (GREEN, "^", "-."), ("#7359A3", "D", ":")]
    profiles = []
    for j, (model, name) in enumerate(MODELS.items()):
        groups = read_scores(model)
        ax = fig.add_axes([.074 + j * .478, .419, .421, .395])
        ax.set_title(f"({'ab'[j]})  {name}", pad=10, fontsize=16, **PAPER)
        ax.set(xlim=(.265, .715), ylim=(50, 105), yticks=range(50, 101, 10))
        ax.set_xticks(BUDGETS, [f"{b:.0%}" for b in BUDGETS])
        ax.set_xlabel("Target keep ratio", fontsize=12, labelpad=3)
        ax.tick_params(length=3, labelsize=11)
        ax.grid(axis="y", color=GRID, lw=.7, zorder=0)
        ax.axhline(100, ls=(0, (4, 3)), lw=1.1, color=MUTED)
        if not j:
            ax.set_ylabel("Score retention (%)", fontsize=12)
        for method, (color, marker, style) in zip(NAMES, styles, strict=True):
            main = method == "qacr_tf"
            scores = [retention(groups, method, b) for b in BUDGETS]
            ax.plot(BUDGETS, scores, color=color, marker=marker, ls=style,
                    lw=2.8 if main else 1.8, ms=8 if main else 6, mec="white", mew=.8,
                    zorder=5 if main else 3, label=NAMES[method])
            if main:
                for b, score in zip(BUDGETS, scores):
                    ax.annotate(f"{score:.2f}", (b, score), xytext=(0, 8),
                                textcoords="offset points", ha="center", fontsize=11.5,
                                weight="bold", color=RED,
                                bbox=dict(boxstyle="square,pad=.03", fc="white", ec="none"))
        profiles.append([100 * groups["qacr_tf", .30][t] / groups["original", 1.][t] for t in TASKS])
    handles = ax.get_legend_handles_labels()[0] + [
        Line2D([], [], color=MUTED, lw=1.1, ls="--", label="Full model")]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=12.5, columnspacing=1.8,
               bbox_to_anchor=(.5, .987))
    fig.text(.50, .254, "(c)  QAViC score retention by benchmark at the 30% target",
             **PAPER, fontsize=15, ha="center")
    ax = fig.add_axes([.129, .032, .844, .16])
    cmap = LinearSegmentedColormap.from_list("retention", ["#F8E6CD", "#F4F6FA", "#ABD0ED", "#174681"])
    ax.imshow(profiles, aspect="auto", cmap=cmap, vmin=40, vmax=102)
    ax.set_xticks(range(len(TASKS)), [t[0] for t in TASKS.values()])
    ax.set_yticks([0, 1], ["4B", "0.8B"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5, labelsize=12)
    ax.spines[:].set_visible(False)
    for j, row in enumerate(profiles):
        for i, value in enumerate(row):
            ax.text(i, j, f"{value:.1f}%", ha="center", va="center", fontsize=12.5,
                    color="white" if value >= 92 else INK, weight="bold")
            ax.add_patch(plt.Rectangle((i-.5, j-.5), 1, 1, fill=False, ec="white", lw=2))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Also export the figures for print.")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "legend.frameon": False, "pdf.fonttype": 42})
    pair, masks, data = load_trace()
    export(selection(pair, masks), "selection", args.pdf_dir)
    export(scoring(masks, data), "scoring", args.pdf_dir)
    export(comparison(), "retention", args.pdf_dir)
