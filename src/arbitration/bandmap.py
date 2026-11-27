"""Band map: where the image's evidence moves from the image tokens to the answer position.

A grayscale copy of the image is patched into the clean run, one depth band at a time,
at the image positions or at the answer position. `rec` is the share of the grayscale
edit's effect that the patch reproduces.
"""

import numpy as np

from .stats import boot_ci


def band_means(table, cond="conflict"):
    """Mean recovered share per band and site, with item-bootstrap intervals."""
    rows = table[table.error.isna() & (table.band >= 0) & (table.cond == cond)]
    n_layers = int(rows.hi.max())
    out = []
    for band, group in rows.groupby("band"):
        entry = {"band": int(band), "depth": float(group.lo.iloc[0]) / n_layers}
        for site in ("image", "answer"):
            values = group[group.site == site].rec.to_numpy()
            entry[site] = float(np.mean(values))
            entry[f"{site}_ci"] = boot_ci(values)
        out.append(entry)
    return out


def crossing_depth(image, answer, depths):
    """Depth at which the answer-position share overtakes the image-position share.

    Linear interpolation between the two bands on either side of the crossing.
    Returns None when the two curves do not cross.
    """
    gap = np.asarray(image, dtype=float) - np.asarray(answer, dtype=float)
    for band in range(len(gap)):
        if gap[band] > 0:
            continue
        if band == 0:
            return float(depths[0])
        step = gap[band - 1] / (gap[band - 1] - gap[band])
        return float(depths[band - 1] + (depths[band] - depths[band - 1]) * step)
    return None
