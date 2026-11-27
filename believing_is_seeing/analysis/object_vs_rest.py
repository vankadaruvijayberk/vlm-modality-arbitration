"""Table 1, last column: graying the contradicting object against graying the rest.

The shift is the change of the margin against the clean image. The column is the
mean shift for the object minus the mean shift for the rest of the image, with a
paired bootstrap over items.
"""

from arbitration.stats import paired_boot
from common import interval, load, models, paper_values, save


def main():
    paper = paper_values("table1")
    rows = []
    for model in models():
        items = load("objrest", model["tag"])
        object_shift = items.g_gray_object - items.g_clean
        rest_shift = items.g_gray_rest - items.g_clean
        diff = paired_boot(object_shift, rest_shift)
        rows.append(
            {
                "model": model["name"],
                "items": len(items),
                "object": round(object_shift.mean(), 2),
                "rest": round(rest_shift.mean(), 2),
                "object_minus_rest": interval(diff["diff"], *diff["ci"]),
                "paper": interval(*paper[model["tag"]]["object_minus_rest"]),
            }
        )
    save(rows, "table1_object_vs_rest")


if __name__ == "__main__":
    main()
