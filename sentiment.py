"""Fit one vocabulary on the official IMDb training split."""

import argparse
import re
import tarfile

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


def reviews(archive):
    splits = {"train": ([], []), "test": ([], [])}
    with tarfile.open(archive, "r|gz") as data:
        for member in data:
            match = re.fullmatch(
                r"aclImdb/(train|test)/(neg|pos)/\d+_\d+\.txt", member.name
            )
            if match and member.isfile():
                split, label = match.groups()
                texts, labels = splits[split]
                texts.append(
                    data.extractfile(member).read().decode().replace("<br />", " ")
                )
                labels.append(int(label == "pos"))
    return splits


def features(train, test):
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=40000)
    return vectorizer.fit_transform(train), vectorizer.transform(test)


def evaluate(splits):
    train, y = splits["train"]
    test, truth = splits["test"]
    x, xt = features(train, test)
    print("train", len(y), "test", len(truth), "features", x.shape[1])
    for clf in (
        MultinomialNB(),
        LogisticRegression(max_iter=500),
        LinearSVC(random_state=42),
    ):
        predictions = clf.fit(x, y).predict(xt)
        print(
            type(clf).__name__,
            "accuracy",
            round(accuracy_score(truth, predictions), 5),
            "macro-F1",
            round(f1_score(truth, predictions, average="macro"), 5),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    evaluate(reviews(parser.parse_args().archive))
