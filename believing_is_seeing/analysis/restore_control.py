"""Restoration control: restore the clean pixels of one region on a blurred image.

The baseline is the whole image under blur 8. Each arm restores the clean pixels in
the object, in a region of the same area elsewhere, or in the rest of the image.
Values are changes of the image's win rate in percentage points.
"""

import numpy as np

from arbitration.stats import paired_boot
from common import interval, load, models, paper_values, save

ARMS = {"object": "object", "elsewhere": "random", "rest": "rest"}


def win_change(items, arm):
    restored = items[f"s_restore1_{arm}"].to_numpy(dtype=float)
    keep = np.isfinite(restored)
    change = paired_boot((restored[keep] > 0).astype(float), (items.s_clean.to_numpy()[keep] > 0).astype(float))
    return 100 * change["diff"], 100 * change["ci"][0], 100 * change["ci"][1]


def main():
    paper = paper_values("restore_control")
    rows = []
    for model in models():
        if model["restore_table"] is None:
            continue
        items = load("enh", model["restore_table"])
        row = {"model": model["name"], "items": len(items), "blurred_image_win": round((items.s_clean > 0).mean(), 3)}
        for label, arm in ARMS.items():
            row[label] = interval(*win_change(items, arm), digits=1)
            row[f"{label}_paper"] = interval(*paper[model["tag"]][label], digits=1)
        rows.append(row)
    save(rows, "restore_control")


if __name__ == "__main__":
    main()
