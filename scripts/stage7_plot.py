"""Publication figures for stage 7. Use the local .venv-eval environment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
FIG = ROOT / "figures"
COLORS = ["#536a91", "#b74a35", "#117866", "#76579b"]
INK = "#192b37"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def structure():
    data = json.loads((ROOT / "ai_review/summary.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    fig.subplots_adjust(bottom=.21, top=.78, wspace=.37)
    fig.text(.08, .96, "Visible structural errors in targeted image generation", weight="bold", fontsize=16)
    fig.text(.08, .89, "120 prompts  /  2 seeds  /  4 models     •     One AI review per image, no human labels",
             color="#44576b", fontsize=11)
    categories = ["people", "objects", "scenes", "overall"]
    labels = ["People", "Objects", "Scenes", "All"]
    for i, (model, title) in enumerate(zip(["base", "pruned", "full", "cloud"],
                                            ["4B Base", "Pruned", "Distilled", "9B Base"])):
        x = np.arange(4) + .2*(i-1.5)
        for j, category in enumerate(categories):
            r = data[category][model]
            y = 100*r["rate"]
            left.bar(x[j], y, .165, color=COLORS[i], label=title if not j else None)
            left.text(x[j], y+2, f"{r['severe']}/{r['judged']}", ha="center", va="bottom",
                      rotation=90, fontsize=8.5, color=COLORS[i])
    left.set(xticks=np.arange(4), xticklabels=labels, ylim=(0, 110), yticks=np.arange(0, 101, 20),
             ylabel="Clear or severe error rate (%)")
    left.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.14),
                handlelength=1.1, columnspacing=1.2)
    right.set_title("Distilled minus pruned", loc="left", weight="bold", pad=16)
    right.axvline(0, color="#8b99a5", lw=1.1, ls="--")
    for j, category in enumerate(categories):
        r = data[category]["pruned_to_full"]
        low, high = np.multiply(r["ci95"], 100)
        value = r["delta"]*100
        right.hlines(j, low, high, lw=2.3, color=COLORS[2])
        right.plot(value, j, "o", color=COLORS[2], ms=7)
        right.text(value, j-.19, f"{value:+.1f}  [{low:.1f}, {high:.1f}]", ha="center", fontsize=9)
    right.set(yticks=range(4), yticklabels=labels, xlim=(-41, 13), ylim=(3.6, -.6),
              xlabel="Paired difference (percentage points)")
    for ax, axis in [(left, "y"), (right, "x")]:
        ax.grid(axis=axis, color="#e1e7ec")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#bac6cf")
        ax.tick_params(length=0, pad=6)
    fig.text(.08, .014, "Left: errors / judgeable images.    Right: jointly judgeable pairs only, "
             "95% prompt bootstrap intervals stratified by category.", fontsize=9, color="#44576b")
    save(fig, "structure")


if __name__ == "__main__":
    structure()
