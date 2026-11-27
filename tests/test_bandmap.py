import numpy as np
import pandas as pd

from arbitration import bandmap


def test_crossing_is_interpolated_between_bands():
    image = [0.9, 0.6, 0.2, 0.1]
    answer = [0.1, 0.2, 0.6, 0.9]
    depths = [0.0, 0.25, 0.5, 0.75]
    assert bandmap.crossing_depth(image, answer, depths) == 0.375


def test_no_crossing_returns_none():
    assert bandmap.crossing_depth([0.9, 0.8], [0.1, 0.2], [0.0, 0.5]) is None


def test_band_means_reads_depth_from_the_band_entry_layer():
    rows = []
    for band, (lo, hi) in enumerate([(0, 4), (4, 8)]):
        for site, rec in (("image", 0.8 - 0.5 * band), ("answer", 0.2 + 0.5 * band)):
            for item in range(5):
                rows.append(
                    {"band": band, "lo": lo, "hi": hi, "site": site, "cond": "conflict", "rec": rec, "error": None}
                )
    bands = bandmap.band_means(pd.DataFrame(rows))
    assert [b["depth"] for b in bands] == [0.0, 0.5]
    assert np.isclose(bands[0]["image"], 0.8) and np.isclose(bands[1]["answer"], 0.7)
