# IMDb sentiment classification

**Does a longer review make sentiment easier to predict?** I revisited our text classification project by grouping 25,000 held-out reviews by length and comparing a count-based model with a TF-IDF classifier.

[Original algorithms](research/implementation.md) · [Class report](research/writeup.pdf) · [Naive Bayes from scratch](scratch.py) · [Analysis](analyze.py)

![Review length distribution and accuracy by token count](results/lengths.png)

The median review contains 164 tokens under the count model’s tokenizer. TF-IDF with logistic regression led in all five groups. Neither curve improves consistently with length. Just 1,012 reviews reached 600 tokens, so the last point carries more sampling uncertainty than the middle groups. [Inspect the counts](results/lengths.csv).

## From counts to a decision

![Test accuracy for four classifiers on 25,000 IMDb reviews](results/chart.svg)

The [handwritten classifier](scratch.py) counts words separately for positive and negative reviews. Adding one to each count keeps unseen class frequencies from becoming zero. Prediction starts with the class prior and adds the log probability ratio for each known word. This makes the calculation easy to inspect, but reversing the order of the words leaves the score unchanged.

| Features | Classifier | Test accuracy |
|---|---|---:|
| Token counts | NumPy Naive Bayes | 81.43% |
| TF-IDF | Multinomial Naive Bayes | 83.48% |
| TF-IDF | Linear SVM | 87.74% |
| TF-IDF | Logistic regression | 88.90% |

The [library comparison](sentiment.py) fits a shared 40,000-term vocabulary on the 25,000 labeled training reviews from the [Stanford IMDb dataset](https://ai.stanford.edu/~amaas/data/sentiment/). Only the last three rows hold the representation fixed. Changing from raw counts to TF-IDF also changes vocabulary filtering.

## A closer look at BERT

![Two attention heads from the original project on the same example](results/attention.png)

Read across a row to see where that query token places weight. The first row shows CLS attending to itself with weight 0.577 in the first panel and 0.049 in the second. The [original exports](research/notebooks/BERT/) use different heads and different layers. This example illustrates how attention varies. It cannot isolate a depth effect or explain the classifier’s decision on its own.

The original report recorded 84.012% for Naive Bayes and 91.844% for XLNet. The transformer results and attention matrices come from the coursework. The new runs cover the four lightweight classifiers above.

## Does the count model match scikit-learn?

Both implementations classified **20,358 of 25,000 reviews correctly (81.432%)**. They agreed on every label across all five review-length groups, including the 4,642 mistakes. Replacing the counting code alone did not fix any errors.

I used the official split, the same tokenizer, raw token counts, a training-only vocabulary, empirical class priors and add-one smoothing. The check compares every token’s learned log odds with scikit-learn’s MultinomialNB before comparing predictions. The TF-IDF benchmark elsewhere in this project changes the features and answers a separate question.

[Comparison code](compare.py) · [Results by review length](results/comparison.csv)

## Reproduce with Python 3.12

Run from the project root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
curl -fL https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz -o imdb.tar.gz
python sentiment.py imdb.tar.gz
python scratch.py imdb.tar.gz
python compare.py imdb.tar.gz
python analyze.py imdb.tar.gz
```

## About this project

This is a revisit of a project I worked on at McGill University in COMP 551 with Maxim Boucher and Allison Mazurek. I implemented Naive Bayes, the MLP and BERT attention extraction, helped implement BERT and contributed to the write-up.

The [original class write-up](research/writeup.pdf) and [submitted notebooks](research/notebooks/) are preserved as submitted. The Python scripts, tests and new figures are a later revisit. The installation steps above apply to those scripts. The notebooks retain their original paths and environment assumptions.
