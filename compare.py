"""Hold the training corpus, token counts, smoothing and priors fixed."""

import csv
import sys

import numpy as np
from scratch import fit, predict, words
from sentiment import reviews
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


def compare(archive):
    data = reviews(archive)
    train, y = data["train"]
    test, labels = data["test"]
    truth = np.array(labels)
    manual = fit(train, y)
    vectorizer = CountVectorizer(analyzer=words)
    model = MultinomialNB(alpha=1).fit(vectorizer.fit_transform(train), y)
    vocab = vectorizer.get_feature_names_out()
    assert set(vocab) == manual[1].keys()
    np.testing.assert_allclose(
        model.feature_log_prob_[1] - model.feature_log_prob_[0],
        [manual[1][w] for w in vocab],
        atol=1e-12,
    )
    a = np.array([predict(manual, t) for t in test])
    b = model.predict(vectorizer.transform(test))
    lengths = np.array([len(words(t)) for t in test])
    with open("results/comparison.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["tokens", "n", "scratch_correct", "sklearn_correct", "disagreements"]
        )
        for low, high in [
            (0, 75),
            (75, 150),
            (150, 300),
            (300, 600),
            (600, np.inf),
            (0, np.inf),
        ]:
            mask = (lengths >= low) & (lengths < high)
            writer.writerow(
                [
                    f"[{low}, {high})",
                    mask.sum(),
                    (a[mask] == truth[mask]).sum(),
                    (b[mask] == truth[mask]).sum(),
                    (a[mask] != b[mask]).sum(),
                ]
            )


if __name__ == "__main__":
    compare(sys.argv[1])
