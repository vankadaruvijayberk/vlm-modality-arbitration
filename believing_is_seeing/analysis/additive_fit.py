"""Table 1, columns a and b: weights of image clarity and prior strength per model.

Reads the clean-image outcomes and the blur and noise dose grid of each model and
refits the additive model. Qwen2.5-VL has no dose grid under the common protocol;
its weights come from its run under one pinned library version (the dagger in Table 1).
"""

import pandas as pd

from arbitration.additive import fit_additive
from common import PER_ITEM, interval, load, models, paper_values, save


def read(stem):
    return pd.read_parquet(PER_ITEM / f"{stem}.parquet")


def fit_tables(model):
    if "pinned_fit" in model:
        pinned = model["pinned_fit"]
        return read(pinned["outcomes"]), read(pinned["dose"])
    return read(f"outcomes_x_{model['tag']}"), load("dose", model["dose_table"])


def image_win_rate(model):
    outcomes = read(f"outcomes_x_{model['tag']}")
    valid = (outcomes.source == "whoops_aha") & outcomes.error.isna() & outcomes.prior_valid_maxsum.astype(bool)
    return float(outcomes[valid].win_maxsum.mean())


def main():
    paper = paper_values("table1")
    rows = []
    for model in models():
        fit = fit_additive(*fit_tables(model))
        printed = paper[model["tag"]]
        rows.append(
            {
                "model": model["name"],
                "image_win": round(image_win_rate(model), 3),
                "image_win_paper": printed["image_win"],
                "a": interval(fit["a"], *fit["a_ci"]),
                "a_paper": interval(*printed["a"]),
                "b": interval(fit["b"], *fit["b_ci"]),
                "b_paper": interval(*printed["b"]),
                "heldout_deviance": round(fit["heldout"], 3),
                "fit_rows": fit["n_rows"],
                "fit_items": fit["n_items"],
            }
        )
    save(rows, "table1_additive_fit")


if __name__ == "__main__":
    main()
