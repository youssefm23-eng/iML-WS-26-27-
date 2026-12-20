"""Loaders for the three real datasets used in the experiments.

All datasets are downloaded from OpenML on first use and cached in :data:`DATA_HOME`:

=====================  ======  =======================================================
Dataset                OpenML  Used for
=====================  ======  =======================================================
King County houses     42092   CFI (``sqft_living = sqft_above + sqft_basement``)
Credit-card default    42477   PFI and PIMP (accuracy vs. log-loss)
Diamonds               42225   LOCO (``carat`` is hidden in ``x * y * z``)
=====================  ======  =======================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")

HOUSE_SALES_ID = 42092
CREDIT_DEFAULT_ID = 42477
DIAMONDS_ID = 42225

# OpenML #42477 names the features x1..x23. These are the names from the UCI description
# (Yeh & Lien, 2009), in the same order.
CREDIT_FEATURE_NAMES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)],
]


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular dataset.

    :param name: Human-readable dataset name.
    :param X: Numeric feature matrix without missing values.
    :param y: Target vector.
    :param info: Facts recorded while loading (e.g. how many rows were dropped and why).
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    info: dict = field(default_factory=dict)


def fetch_frame(data_id: int, data_home: str | Path = DATA_HOME) -> pd.DataFrame:
    """Download (or read from cache) an OpenML dataset as one data frame, target included."""
    return fetch_openml(data_id=data_id, as_frame=True, parser="auto", data_home=data_home).frame


# --------------------------------------------------------------------------------------------
# King County house sales (CFI)
# --------------------------------------------------------------------------------------------


def living_area_identity_violations(frame: pd.DataFrame) -> pd.Series:
    """Rows where ``sqft_living != sqft_above + sqft_basement`` (missing values count as violations)."""
    return ~(frame["sqft_living"] == frame["sqft_above"] + frame["sqft_basement"])


def prepare_house_sales(frame: pd.DataFrame, max_violation_share: float = 0.01) -> Dataset:
    """Clean the raw King County frame.

    ``sqft_basement`` is converted to numbers, rows that break the living-area identity are dropped,
    ``id`` and ``date`` are removed and the target becomes ``log(price)``.

    :param frame: Raw frame with at least the King County columns and ``price``.
    :param max_violation_share: Abort if more than this share of rows breaks the identity: then the
        identity is not a reliable "ground truth" and the CFI experiment would be meaningless.
    """
    frame = frame.copy()
    frame["sqft_basement"] = pd.to_numeric(frame["sqft_basement"], errors="coerce")
    violations = living_area_identity_violations(frame)
    n_violations = int(violations.sum())
    if n_violations > max_violation_share * len(frame):
        raise ValueError(
            f"{n_violations} of {len(frame)} rows break sqft_living = sqft_above + sqft_basement; "
            "choose another dataset"
        )
    frame = frame.loc[~violations]

    X = frame.drop(columns=["price", "id", "date"], errors="ignore")
    if "zipcode" in X:
        X["zipcode"] = X["zipcode"].astype(int)
    X = X.astype(float)
    y = np.log(frame["price"].astype(float)).rename("log_price")
    info = {"n_rows_raw": len(violations), "n_identity_violations": n_violations, "n_rows": len(X)}
    return Dataset(name="king_county_house_sales", X=X, y=y, info=info)


def load_house_sales(data_home: str | Path = DATA_HOME) -> Dataset:
    """King County house sales (OpenML #42092, the unmodified Kaggle file): 21,613 sales, target log(price)."""
    return prepare_house_sales(fetch_frame(HOUSE_SALES_ID, data_home))


# --------------------------------------------------------------------------------------------
# Default of credit card clients (PFI, PIMP)
# --------------------------------------------------------------------------------------------


def prepare_credit_default(frame: pd.DataFrame) -> Dataset:
    """Rename OpenML's ``x1..x23`` to the UCI feature names and make the target ``default`` (0/1)."""
    frame = frame.drop(columns=["id"], errors="ignore")
    X = frame[[f"x{i}" for i in range(1, 24)]].copy()
    X.columns = CREDIT_FEATURE_NAMES
    y = frame["y"].astype(int).rename("default")
    info = {"n_rows": len(X), "default_rate": float(y.mean())}
    return Dataset(name="credit_card_default", X=X.astype(float), y=y, info=info)


def load_credit_default(data_home: str | Path = DATA_HOME) -> Dataset:
    """Default of Credit Card Clients, Taiwan (OpenML #42477, all 30,000 rows): target = default next month."""
    return prepare_credit_default(fetch_frame(CREDIT_DEFAULT_ID, data_home))


# --------------------------------------------------------------------------------------------
# Diamonds (LOCO)
# --------------------------------------------------------------------------------------------

DIAMOND_CATEGORICALS = ["cut", "color", "clarity"]


def prepare_diamonds(frame: pd.DataFrame) -> Dataset:
    """Drop diamonds with a zero dimension and one-hot encode cut, color and clarity.

    The raw numeric columns (``carat``, ``depth``, ``table``, ``x``, ``y``, ``z``) stay untouched, so that
    a linear model really has to *multiply* x, y and z to recover the volume.
    """
    zero_dimension = (frame[["x", "y", "z"]] == 0).any(axis=1)
    frame = frame.loc[~zero_dimension]
    X = pd.get_dummies(frame.drop(columns="price"), columns=DIAMOND_CATEGORICALS, drop_first=True, dtype=float)
    y = frame["price"].astype(float)
    info = {"n_rows_raw": len(zero_dimension), "n_zero_dimension": int(zero_dimension.sum()), "n_rows": len(X)}
    return Dataset(name="diamonds", X=X.astype(float), y=y, info=info)


def load_diamonds(data_home: str | Path = DATA_HOME) -> Dataset:
    """Diamonds (OpenML #42225): 53,940 diamonds, target = price in USD."""
    return prepare_diamonds(fetch_frame(DIAMONDS_ID, data_home))
