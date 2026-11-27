import numpy as np
import pytest

from arbitration import scoring


def test_aggregation_rules():
    sums, lengths = [-2.0, -3.0, -6.0], [1, 3, 2]
    assert scoring.aggregate(sums, lengths, "maxsum") == -2.0
    assert scoring.aggregate(sums, lengths, "maxnorm") == -1.0
    assert scoring.aggregate(sums, lengths, "lse") == pytest.approx(np.log(np.exp(sums).sum()))


def test_unknown_rule_is_an_error():
    with pytest.raises(ValueError):
        scoring.aggregate([-1.0], [1], "mean")


def test_margin_sign_gives_the_winner():
    image_set = [(-1.0, 1), (-4.0, 2)]
    prior_set = [(-2.5, 1)]
    assert scoring.margin(image_set, prior_set) == 1.5
    assert scoring.image_wins([1.5, -0.2, 0.0]).tolist() == [True, False, False]


def test_prior_strength_and_validity():
    text_only = np.array([-3.0, 0.5])
    assert scoring.prior_strength(text_only).tolist() == [3.0, -0.5]
    assert scoring.prior_valid(text_only).tolist() == [True, False]
