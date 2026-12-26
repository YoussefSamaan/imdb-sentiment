from scratch import fit, predict


def test_log_odds():
    model = fit(["lovely bright", "dull slow"], [1, 0])
    assert predict(model, "lovely unknown")
    assert not predict(model, "slow slow")
