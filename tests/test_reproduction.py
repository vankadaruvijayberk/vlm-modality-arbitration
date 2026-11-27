"""The analysis scripts must print the values that are in the papers.

Each script recomputes one table from the per-item results in the repository and
writes its own value beside the paper's. These tests run the scripts and compare
the two columns.
"""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER2 = ROOT / "believing_is_seeing"
PAPER1 = ROOT / "trust_what_they_can_discern"


def run(script):
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True, cwd=ROOT)


def numbers(cell):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", str(cell))]


def table(name):
    return pd.read_csv(PAPER2 / "results" / "tables" / f"{name}.csv")


def test_table1_additive_weights():
    run(PAPER2 / "analysis" / "additive_fit.py")
    fits = table("table1_additive_fit")
    assert len(fits) == 11
    assert (fits.image_win == fits.image_win_paper).all()
    assert (fits.a == fits.a_paper).all()
    assert (fits.b == fits.b_paper).all()


def test_table1_crossing_depth():
    run(PAPER2 / "analysis" / "crossing_depth.py")
    depths = table("table1_crossing_depth")
    assert len(depths) == 11
    assert (depths.crossing == depths.crossing_paper).all()


def test_table1_object_against_rest():
    run(PAPER2 / "analysis" / "object_vs_rest.py")
    rows = table("table1_object_vs_rest")
    assert len(rows) == 11
    for _, row in rows.iterrows():
        # One bootstrap bound of one model differs from the paper by 0.01.
        assert numbers(row.object_minus_rest) == pytest.approx(numbers(row.paper), abs=0.011)
    assert (rows.object_minus_rest == rows.paper).sum() == 10


def test_restoration_control():
    run(PAPER2 / "analysis" / "restore_control.py")
    rows = table("restore_control")
    assert len(rows) == 9
    for arm in ("object", "elsewhere", "rest"):
        assert (rows[arm] == rows[f"{arm}_paper"]).all()


def test_first_paper_head_numbers():
    out = subprocess.run(
        [sys.executable, str(PAPER1 / "analysis" / "heads_and_geometry.py")],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout
    checked = 0
    for line in out.splitlines():
        match = re.search(r"recomputed\s+(-?[\d.]+)\s+paper (-?[\d.]+)", line)
        if match:
            printed = match.group(2)
            half_digit = 0.5 * 10.0 ** -len(printed.partition(".")[2])
            assert float(match.group(1)) == pytest.approx(float(printed), abs=1.01 * half_digit)
            checked += 1
    assert checked == 13
