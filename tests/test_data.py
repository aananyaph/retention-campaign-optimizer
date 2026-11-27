"""Unit tests for data loader, schema, treatment/churn logic, SMD, and ATE."""

import numpy as np
import pandas as pd
import pytest

from uplift.config import Config, load_config
from uplift.data import (
    EXPECTED_COLUMNS,
    clean_and_transform_data,
    compute_ate,
    compute_smd,
    fit_propensity_score,
)


@pytest.fixture
def sample_config() -> Config:
    """Fixture providing loaded project configuration."""
    return load_config()


@pytest.fixture
def toy_raw_df() -> pd.DataFrame:
    """Create a controlled toy raw DataFrame conforming to Hillstrom schema."""
    return pd.DataFrame(
        {
            "recency": [10, 6, 3, 12, 1, 5],
            "history_segment": [
                "1) $0 - $100",
                "2) $100 - $200",
                "1) $0 - $100",
                "3) $200 - $350",
                "1) $0 - $100",
                "2) $100 - $200",
            ],
            "history": [50.0, 150.0, 80.0, 250.0, 30.0, 120.0],
            "mens": [1, 0, 1, 0, 1, 0],
            "womens": [0, 1, 0, 1, 0, 1],
            "zip_code": ["Urban", "Suburban", "Rural", "Urban", "Suburban", "Rural"],
            "newbie": [0, 1, 0, 1, 0, 1],
            "channel": ["Web", "Phone", "Multichannel", "Web", "Phone", "Multichannel"],
            "segment": [
                "Mens E-Mail",
                "No E-Mail",
                "Womens E-Mail",
                "No E-Mail",
                "Mens E-Mail",
                "Womens E-Mail",
            ],
            "visit": [1, 0, 1, 0, 0, 1],
            "conversion": [0, 0, 1, 0, 0, 0],
            "spend": [0.0, 0.0, 45.0, 0.0, 0.0, 0.0],
        }
    )


def test_schema_verification(toy_raw_df: pd.DataFrame):
    """Test that all required Hillstrom columns exist in raw dataset schema."""
    for col in EXPECTED_COLUMNS:
        assert col in toy_raw_df.columns, f"Missing expected column: {col}"


def test_treatment_and_churn_construction(toy_raw_df: pd.DataFrame, sample_config: Config):
    """Test binary treatment and churn proxy transformations."""
    cleaned = clean_and_transform_data(toy_raw_df, sample_config)

    # Treatment: segment != "No E-Mail"
    # Row 0: Mens E-Mail -> 1
    # Row 1: No E-Mail   -> 0
    # Row 2: Womens E-Mail -> 1
    # Row 3: No E-Mail   -> 0
    # Row 4: Mens E-Mail -> 1
    # Row 5: Womens E-Mail -> 1
    expected_treatment = [1, 0, 1, 0, 1, 1]
    assert cleaned["treatment"].tolist() == expected_treatment

    # Churn proxy: 1 - visit
    # visit is [1, 0, 1, 0, 0, 1]
    # churn should be [0, 1, 0, 1, 1, 0]
    expected_churn = [0, 1, 0, 1, 1, 0]
    assert cleaned["churn"].tolist() == expected_churn

    # customer_id assigned
    assert "customer_id" in cleaned.columns
    assert len(cleaned["customer_id"].unique()) == len(cleaned)


def test_no_nulls_in_critical_columns(toy_raw_df: pd.DataFrame, sample_config: Config):
    """Ensure clean_and_transform_data verifies absence of nulls."""
    cleaned = clean_and_transform_data(toy_raw_df, sample_config)
    critical_cols = [
        "customer_id",
        "treatment",
        "churn",
        "customer_value",
        "visit",
        "conversion",
        "spend",
    ]
    for c in critical_cols:
        assert not cleaned[c].isnull().any(), f"Unexpected null in column: {c}"


def test_compute_ate_known_toy_values():
    """Verify ATE calculation against analytically computed known values."""
    # Treated: Y = [10, 12, 14] -> mean = 12.0, var(ddof=1) = 4.0, n1 = 3
    # Control: Y = [4, 6, 8]    -> mean = 6.0,  var(ddof=1) = 4.0, n0 = 3
    # Expected ATE = 12.0 - 6.0 = 6.0
    # SE = sqrt(4/3 + 4/3) = sqrt(8/3) ≈ 1.63299
    df_toy = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 0, 0, 0],
            "outcome": [10.0, 12.0, 14.0, 4.0, 6.0, 8.0],
        }
    )
    res = compute_ate(df_toy, outcome_col="outcome", treatment_col="treatment", alpha=0.05)

    assert pytest.approx(res["ate"], abs=1e-5) == 6.0
    assert pytest.approx(res["mean_treated"], abs=1e-5) == 12.0
    assert pytest.approx(res["mean_control"], abs=1e-5) == 6.0
    assert pytest.approx(res["se"], abs=1e-4) == np.sqrt(8.0 / 3.0)
    assert res["p_value"] < 0.05
    assert res["ci_lower"] < 6.0 < res["ci_upper"]


def test_compute_smd_known_toy_values():
    """Verify SMD calculation against analytically computed known values."""
    # Balanced feature: identical means in treated and control
    # Imbalanced feature: completely shifted means
    df_smd = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "balanced_num": [2.0, 4.0, 2.0, 4.0, 3.0, 3.0, 3.0, 3.0],  # mean_t=3, mean_c=3 -> smd=0
            "imbalanced_num": [10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0],  # massive shift
        }
    )
    smd_res = compute_smd(
        df_smd, covariate_cols=["balanced_num", "imbalanced_num"], treatment_col="treatment"
    )

    balanced_row = smd_res[smd_res["covariate"] == "balanced_num"].iloc[0]
    imbalanced_row = smd_res[smd_res["covariate"] == "imbalanced_num"].iloc[0]

    assert pytest.approx(balanced_row["smd"], abs=1e-5) == 0.0
    assert not balanced_row["is_imbalanced"]

    assert imbalanced_row["abs_smd"] > 0.1
    assert imbalanced_row["is_imbalanced"]


def test_propensity_score_overlap():
    """Verify propensity score calculation returns values strictly within (0, 1)."""
    np.random.seed(42)
    n = 200
    df_synth = pd.DataFrame(
        {
            "x1": np.random.normal(0, 1, n),
            "x2": np.random.binomial(1, 0.5, n),
            "cat": np.random.choice(["A", "B", "C"], n),
            "treatment": np.random.binomial(1, 0.67, n),
        }
    )
    scores = fit_propensity_score(
        df_synth, covariate_cols=["x1", "x2", "cat"], treatment_col="treatment"
    )
    assert len(scores) == n
    assert np.all(scores > 0.0)
    assert np.all(scores < 1.0)
    # Mean propensity should be near true empirical proportion (~0.67)
    assert 0.5 < np.mean(scores) < 0.8
