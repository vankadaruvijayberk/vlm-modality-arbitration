"""Paths and helpers shared by the analysis scripts of this paper."""

import json
from pathlib import Path

import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
PER_ITEM = PAPER_DIR / "results" / "per_item"
TABLES = PAPER_DIR / "results" / "tables"


def models():
    return json.loads((PAPER_DIR / "configs" / "models.json").read_text())


def paper_values(section):
    return json.loads((Path(__file__).parent / "paper_values.json").read_text())[section]


def load(kind, name):
    """Read one per-item table, for example load("dose", "llava15_x_d336")."""
    table = pd.read_parquet(PER_ITEM / f"{kind}_x_{name}.parquet")
    return table[table.error.isna()] if "error" in table else table


def interval(value, low, high, digits=2):
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def save(rows, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / f"{name}.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nwritten to results/tables/{name}.csv")
