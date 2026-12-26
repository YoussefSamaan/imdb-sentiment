from sentiment import features


def test_unseen_words():
    x, xt = features(["nice movie", "nice film"], ["unknown unknown", "nice"])
    assert x.shape == xt.shape == (2, 1)
    assert xt[0].nnz == 0 and xt[1].nnz == 1
