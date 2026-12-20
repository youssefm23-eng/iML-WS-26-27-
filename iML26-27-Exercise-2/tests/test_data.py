"""Offline tests of the preprocessing on tiny hand-made frames (no download)."""

from __future__ import annotations

import pandas as pd
import pytest

from iml_fool_methods.data import (
    CREDIT_FEATURE_NAMES,
    prepare_credit_default,
    prepare_diamonds,
    prepare_house_sales,
)


def _houses(basement: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "date": ["20141013T000000"] * 3,
            "price": [100_000.0, 200_000.0, 300_000.0],
            "sqft_living": [1000, 1500, 2000],
            "sqft_above": [1000, 1200, 1500],
            "sqft_basement": basement,
            "zipcode": pd.Categorical(["98001", "98002", "98003"]),
        }
    )


def test_house_sales_converts_text_and_keeps_valid_rows():
    data = prepare_house_sales(_houses(["0", "300", "500"]))
    assert list(data.X.columns) == ["sqft_living", "sqft_above", "sqft_basement", "zipcode"]
    assert data.info["n_identity_violations"] == 0
    assert data.X["zipcode"].tolist() == [98001, 98002, 98003]
    assert data.y.iloc[0] == pytest.approx(11.5129, abs=1e-4)


def test_house_sales_drops_or_rejects_violations():
    data = prepare_house_sales(_houses([0, 300, 499]), max_violation_share=0.5)
    assert data.info["n_identity_violations"] == 1
    assert len(data.X) == 2
    with pytest.raises(ValueError):
        prepare_house_sales(_houses([0, 300, 499]), max_violation_share=0.01)


def test_credit_default_renames_columns():
    frame = pd.DataFrame({f"x{i}": [i, i] for i in range(1, 24)})
    frame["id"] = [1, 2]
    frame["y"] = pd.Categorical(["0", "1"])
    data = prepare_credit_default(frame)
    assert list(data.X.columns) == CREDIT_FEATURE_NAMES
    assert data.X.loc[0, "AGE"] == 5
    assert data.y.tolist() == [0, 1]
    assert data.info["default_rate"] == 0.5


def test_diamonds_removes_zero_dimensions_and_encodes_categories():
    frame = pd.DataFrame(
        {
            "carat": [0.2, 0.3, 0.4],
            "cut": pd.Categorical(["Ideal", "Good", "Ideal"]),
            "color": pd.Categorical(["E", "E", "F"]),
            "clarity": pd.Categorical(["SI1", "SI1", "VS1"]),
            "depth": [61.0, 62.0, 60.0],
            "table": [55.0, 56.0, 57.0],
            "price": [400, 500, 600],
            "x": [4.0, 0.0, 4.5],
            "y": [4.0, 4.1, 4.5],
            "z": [2.4, 2.5, 2.7],
        }
    )
    data = prepare_diamonds(frame)
    assert data.info["n_zero_dimension"] == 1
    assert len(data.X) == 2
    assert {"carat", "x", "y", "z"} <= set(data.X.columns)
    assert not {"cut", "color", "clarity"} & set(data.X.columns)
