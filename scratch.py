"""Multinomial Naive Bayes from counts, with a training-only vocabulary."""

import re
import sys
from collections import Counter

import numpy as np
from sentiment import reviews


def words(text):
    return re.findall(r"\b\w\w+\b", text.lower())


def fit(texts, labels):
    counts = [Counter(), Counter()]
    for text, label in zip(texts, labels, strict=True):
        counts[label].update(words(text))
    vocab = counts[0].keys() | counts[1].keys()
    # Add one to each count so a word absent in one class has finite log odds.
    totals = [c.total() + len(vocab) for c in counts]
    odds = {
        w: np.log((counts[1][w] + 1) / totals[1])
        - np.log((counts[0][w] + 1) / totals[0])
        for w in vocab
    }
    neg, pos = np.bincount(labels, minlength=2)
    return np.log(pos / neg), odds


def predict(model, text):
    prior, odds = model
    # Adding log odds avoids multiplying thousands of tiny probabilities.
    return prior + sum(odds.get(w, 0.0) for w in words(text)) > 0


if __name__ == "__main__":
    data = reviews(sys.argv[1])
    model = fit(*data["train"])
    texts, y = data["test"]
    print(
        "Count NB accuracy", np.mean(np.array([predict(model, t) for t in texts]) == y)
    )
