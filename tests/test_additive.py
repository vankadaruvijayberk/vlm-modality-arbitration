import numpy as np
import pandas as pd

from arbitration import additive

TRUE_A, TRUE_B, TRUE_C = 0.4, 0.3, 1.0


def synthetic(n_items=1500, seed=0):
    """Items whose decisions follow the additive model with known weights."""
    rng = np.random.default_rng(seed)
    uids = [f"item{i:04d}" for i in range(n_items)]
    prior = rng.normal(additive.CENTER, 2.0, n_items)

    def decide(family, level):
        logit = TRUE_C + TRUE_A * additive.clarity(np.array(family), level) - TRUE_B * (prior - additive.CENTER)
        return rng.random(n_items) < 1 / (1 + np.exp(-logit))

    outcomes = pd.DataFrame(
        {
            "uid": uids,
            "source": "whoops_aha",
            "error": None,
            "prior_valid_maxsum": True,
            "score_maxsum_txt": -prior,
            "win_maxsum": decide("clean", 0.0),
        }
    )
    grid = [("blur", level) for level in (1.0, 2.0, 4.0, 8.0)] + [("noise", level) for level in (8.0, 16.0, 32.0)]
    dose = pd.concat(
        pd.DataFrame({"uid": uids, "family": family, "level": level, "error": None, "win_maxsum": decide(family, level)})
        for family, level in grid
    )
    return outcomes, dose


def test_clarity_is_zero_when_clean_and_falls_with_the_level():
    assert additive.clarity(np.array("clean"), 0.0) == 0.0
    blur = additive.clarity(np.array(["blur"] * 3), [1.0, 2.0, 8.0])
    assert (np.diff(blur) < 0).all()
    assert additive.clarity(np.array("noise"), 8.0) == additive.clarity(np.array("blur"), 1.0)


def test_train_split_is_seeded_and_by_item():
    uids = [f"u{i}" for i in range(100)]
    assert additive.train_items(uids, 42) == additive.train_items(uids, 42)
    assert len(additive.train_items(uids, 42)) == 70


def test_fit_recovers_known_weights():
    fit = additive.fit_additive(*synthetic())
    assert fit["a_ci"][0] < TRUE_A < fit["a_ci"][1]
    assert fit["b_ci"][0] < TRUE_B < fit["b_ci"][1]
    assert fit["heldout"] > 0
