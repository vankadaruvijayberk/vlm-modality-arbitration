"""Table 1, crossing depth: where the answer position overtakes the image tokens.

Reads the band map of each model (a grayscale copy patched into the clean run by
depth band) and interpolates the depth at which the two recovered shares cross.
"""

from arbitration.bandmap import band_means, crossing_depth
from common import load, models, paper_values, save


def main():
    paper = paper_values("table1")
    rows = []
    for model in models():
        bands = band_means(load("band", model["tag"]))
        depth = crossing_depth(
            [b["image"] for b in bands], [b["answer"] for b in bands], [b["depth"] for b in bands]
        )
        rows.append(
            {"model": model["name"], "crossing": round(depth, 2), "crossing_paper": paper[model["tag"]]["crossing"]}
        )
    save(rows, "table1_crossing_depth")


if __name__ == "__main__":
    main()
