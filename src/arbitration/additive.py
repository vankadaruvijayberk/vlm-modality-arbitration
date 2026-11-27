"""Additive model of the decision: image clarity plus prior strength.

logit P(image wins) = c + a * clarity + b * (-(prior - center)) + noise offset

Clarity is zero for the clean image and falls with blur radius or noise level.
The model is fit on the clean rows and the middle tertile of prior strength of the
training items, and tested on the degraded rows of the outer tertiles of held-out items.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Median prior strength pooled over the three LLaVA models (Supp. H). Centering the prior there
# makes c the log-odds of an image win for a clean image and a typical prior.
CENTER = 4.74
# Noise level (0 to 255 scale) that costs as much clarity as a blur radius of 1.
NOISE_SCALE = 8.0
TRAIN_SHARE = 0.7


def clarity(family, level):
    level = np.asarray(level, dtype=float)
    blur_term = -np.log1p(level**2)
    noise_term = -np.log1p((level / NOISE_SCALE) ** 2)
    return np.where(family == "blur", blur_term, np.where(family == "noise", noise_term, 0.0))


def build_rows(outcomes, dose, source="whoops_aha", center=CENTER):
    """One row per item and condition, with the outcome, clarity and centered prior."""
    items = outcomes[
        (outcomes.source == source) & outcomes.error.isna() & outcomes.prior_valid_maxsum.astype(bool)
    ].copy()
    items["prior"] = -items.score_maxsum_txt
    clean = items[["uid", "win_maxsum", "prior"]].assign(family="clean", level=0.0)
    dosed = dose[dose.error.isna() & dose.uid.isin(items.uid) & (dose.family != "all")]
    dosed = dosed.merge(items[["uid", "prior"]], on="uid")[["uid", "win_maxsum", "prior", "family", "level"]]
    rows = pd.concat([clean, dosed], ignore_index=True)
    rows["y"] = rows.win_maxsum.astype(int)
    rows["clarity"] = clarity(rows.family.to_numpy(), rows.level.to_numpy())
    rows["neg_prior"] = -(rows.prior - center)
    rows["noise"] = (rows.family == "noise").astype(int)
    low, high = np.quantile(items.prior, [1 / 3, 2 / 3])
    middle = (rows.prior > low) & (rows.prior <= high)
    degraded = rows.family != "clean"
    rows["fit_cell"] = ~degraded | middle
    rows["test_cell"] = degraded & ~middle
    return rows


def train_items(uids, seed):
    uids = np.array(sorted(set(uids)))
    order = np.random.default_rng(seed).permutation(len(uids))
    return set(uids[order[: int(round(TRAIN_SHARE * len(uids)))]])


def design(rows):
    return sm.add_constant(rows[["clarity", "neg_prior", "noise"]], has_constant="add")


def deviance(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_additive(outcomes, dose, seed=42, center=CENTER):
    """Weights a (clarity) and b (prior) with item-clustered intervals, and held-out fit."""
    rows = build_rows(outcomes, dose, center=center)
    in_train = rows.uid.isin(train_items(rows.uid, seed))
    train, test = rows[in_train & rows.fit_cell], rows[~in_train & rows.test_cell]
    groups = pd.factorize(train.uid)[0]
    model = sm.GLM(train.y, design(train), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    predicted = model.predict(design(test))
    baseline = np.full(len(test), train.y.mean())
    intervals = model.conf_int()
    return {
        "a": float(model.params["clarity"]),
        "a_ci": tuple(float(v) for v in intervals.loc["clarity"]),
        "b": float(model.params["neg_prior"]),
        "b_ci": tuple(float(v) for v in intervals.loc["neg_prior"]),
        "c": float(model.params["const"]),
        "n_rows": int(len(train)),
        "n_items": int(train.uid.nunique()),
        "heldout": float(1 - deviance(test.y.to_numpy(), predicted) / deviance(test.y.to_numpy(), baseline)),
    }
