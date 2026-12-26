"""Measure how two classifiers handle reviews of different lengths."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from scratch import fit, predict, words
from sentiment import features, reviews


def measure(archive):
    splits = reviews(archive)
    texts, labels = splits["train"]
    reviews_test, truth = splits["test"]
    truth = np.asarray(truth)
    counts = fit(texts, labels)
    nb = np.array([predict(counts, t) for t in reviews_test])
    train, test = features(texts, reviews_test)
    lr = LogisticRegression(max_iter=500).fit(train, labels).predict(test)
    lengths = np.array([len(words(t)) for t in reviews_test])
    print("Overall accuracy", (nb == truth).mean(), (lr == truth).mean())
    print("Median tokens", np.median(lengths))
    bins = [0, 75, 150, 300, 600, np.inf]
    with Path("results/lengths.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["tokens", "reviews", "positive", "nb_correct", "lr_correct"])
        for low, high in zip(bins, bins[1:]):
            selected = (lengths >= low) & (lengths < high)
            label = f"{low}–{high - 1}" if np.isfinite(high) else f"{low}+"
            writer.writerow(
                [
                    label,
                    selected.sum(),
                    truth[selected].sum(),
                    (nb[selected] == truth[selected]).sum(),
                    (lr[selected] == truth[selected]).sum(),
                ]
            )


INK, BLUE, TEAL, RUST = "#142743", "#2456c4", "#08796d", "#b4472a"


def panel(title, subtitle):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.72, bottom=0.14, wspace=0.34)
    fig.text(0.045, 0.88, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.805, subtitle, color="#485c79", fontsize=12)
    for ax in axes:
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color="#e4ebf5")
        ax.set_axisbelow(True)
    return fig, axes


def plot():
    with Path("results/lengths.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, (a, b) = panel(
        "Does review length change the result?",
        "IMDb    /    25,000 held-out reviews    /    Length measured before vocabulary filtering",
    )
    y = np.arange(len(rows))
    n = np.array([int(r["reviews"]) for r in rows])
    a.barh(y, n, color="#aac5f7", height=0.55)
    for i, size in enumerate(n):
        a.text(size + 150, i, f"{size:,}", va="center")
    a.set(xlim=(0, 11000), xlabel="Test reviews")
    for ax in (a, b):
        ax.set_yticks(y, [r["tokens"] for r in rows])
        ax.set_ylim(4.6, -0.6)
    for key, color, label in [
        ("nb_correct", BLUE, "Count NB"),
        ("lr_correct", TEAL, "TF-IDF + logistic"),
    ]:
        accuracy = np.array([int(r[key]) for r in rows]) / n * 100
        b.plot(accuracy, y, "o-", lw=2, ms=8, color=color, label=label)
    b.set(xlim=(78, 92), xlabel="Accuracy (%)")
    b.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.15))
    fig.savefig("results/lengths.png", dpi=160)

    # The original notebook selected different heads for these two exports.
    root = Path("research/notebooks/BERT")
    with (root / "correctTokens.csv").open() as f:
        labels = next(csv.reader(f))
    fig, axes = panel(
        "Where do individual tokens place attention?",
        "One correctly classified example    /    Selected heads    /    Same color scale in both panels",
    )
    for ax, layer, title in zip(
        axes, ["first", "last"], ["First layer · first head", "Last layer · last head"]
    ):
        weights = np.loadtxt(
            root / f"attention_Correct_{layer}_layer.csv", delimiter=","
        )
        assert weights.shape == (len(labels), len(labels))
        ax.grid(False)
        im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=0.60)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Query token")
    fig.colorbar(im, ax=axes, fraction=0.03, label="Attention weight", extend="max")
    fig.savefig("results/attention.png", dpi=170)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    measure(sys.argv[1])
    plot()
