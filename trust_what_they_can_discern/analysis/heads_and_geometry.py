"""Recompute the head and geometry numbers of the paper from the saved tables.

Prints each value beside the one in the paper (supplement, "Head selection" and
"Necessity and graded interventions") and writes the geometry correlations at
k = 40 to results/geometry_k40.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
K = 40


def head_numbers():
    items = pd.read_csv(RESULTS / "items.csv")
    heads = json.loads((RESULTS / "heads.json").read_text())
    ablation = pd.read_csv(RESULTS / "head_ablation.csv")
    scaling = pd.read_csv(RESULTS / "head_scaling.csv")
    wins = items.image_wins
    # The head-signal correlations were computed in the notebook before the label check,
    # against the rank-based label. The two labels agree on 433 of the 435 items.
    rank_wins = items.image_wins_rank_rule
    difference = items.image_heads_contribution - items.prior_heads_contribution
    return {
        "counts": {
            "items": len(items),
            "image_wins": int(wins.sum()),
            "prior_wins": int((1 - wins).sum()),
        },
        "head_layers": {name: float(np.mean([layer for layer, _ in heads[name]])) for name in heads},
        "head_signal_r": {
            "image_heads": stats.pointbiserialr(rank_wins, items.image_heads_contribution)[0],
            "prior_heads": stats.pointbiserialr(rank_wins, items.prior_heads_contribution)[0],
            "difference": stats.pointbiserialr(rank_wins, difference)[0],
        },
        "ablation_gap": ablation.mean().to_dict(),
        "scaling_gap": {"lowest": scaling.mean_gap.min(), "highest": scaling.mean_gap.max()},
    }


def geometry_at_k(k=K):
    table = pd.read_parquet(RESULTS / "attended_geometry.parquet")
    table = table[table.k == k]
    rows = []
    for (mode, metric), group in table.groupby(["mode", "metric"]):
        r, p = stats.pointbiserialr(group.arb, group.value)
        rows.append({"tokens": mode, "metric": metric, "k": k, "r": r, "p": p, "n": len(group)})
    return pd.DataFrame(rows)


def main():
    paper = json.loads((HERE / "paper_values.json").read_text())
    ours = head_numbers()
    for section, values in paper.items():
        for name, value in values.items():
            print(f"{section:14s} {name:22s} recomputed {ours[section][name]:9.3f}   paper {value}")
    geometry = geometry_at_k()
    geometry.to_csv(RESULTS / "geometry_k40.csv", index=False)
    attended = geometry[geometry.tokens == "cfact"].set_index("metric").r
    print("\ncorrelation with the image-win outcome, top-40 tokens attended by the image heads")
    print(attended.round(3).to_string())


if __name__ == "__main__":
    main()
