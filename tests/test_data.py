"""Unit tests for Hillstrom data loading, schema, and RCT validation diagnostics."""

import numpy as np
import pandas as pd
import pytest

from uplift.config import Config, load_config
from uplift.data import EXPECTED_COLUMNS, download_hillstrom, load_hillstrom
from uplift.validate_rct import (
    ate_secondary_outcomes,
    ate_visit,
    compute_smd,
    evaluate_overlap,
    evaluate_treatment_breakdown,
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


def test_download_hillstrom_cached(sample_config: Config):
    """Test that download_hillstrom returns existing cached file path."""
    cached_path = download_hillstrom(sample_config, force_download=False)
    assert cached_path.exists()
    assert cached_path.stat().st_size > 1000


def test_load_hillstrom_transformations(sample_config: Config):
    """Test load_hillstrom returns cleaned DataFrame with treatment, churn, and no missing values."""
    df = load_hillstrom(sample_config)
    assert len(df) >= 60000

    # Binary columns
    for col in ["treatment", "churn", "visit", "conversion"]:
        unique_vals = set(df[col].unique())
        assert unique_vals.issubset({0, 1})

    # Original segment preserved for 3-arm view
    assert "segment" in df.columns
    assert set(df["segment"].unique()) == {"Mens E-Mail", "Womens E-Mail", "No E-Mail"}

    # Proxy churn relationship holds: churn == 1 - visit
    assert (df["churn"] == 1 - df["visit"]).all()

    # Treatment relationship holds: treatment == (segment != 'No E-Mail')
    assert (df["treatment"] == (df["segment"] != "No E-Mail").astype(int)).all()

    # Customer ID assigned and unique
    assert "customer_id" in df.columns
    assert df["customer_id"].nunique() == len(df)


def test_no_nulls_in_critical_columns(sample_config: Config):
    """Ensure load_hillstrom verifies absence of nulls in key columns."""
    df = load_hillstrom(sample_config)
    critical_cols = [
        "customer_id",
        "treatment",
        "churn",
        "customer_value",
        "visit",
        "conversion",
        "spend",
        "segment",
    ]
    for c in critical_cols:
        assert not df[c].isnull().any(), f"Unexpected null found in column: {c}"


def test_ate_visit_known_toy_values():
    """Verify ATE calculation and OLS HC3 cross-check against known toy inputs."""
    # Treated: Y = [1.0, 1.0, 1.0, 0.0] -> mean = 0.75
    # Control: Y = [0.0, 0.0, 0.0, 1.0] -> mean = 0.25
    # Expected ATE = 0.75 - 0.25 = 0.50
    df_toy = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "visit": [1, 1, 1, 0, 0, 0, 0, 1],
            "churn": [0, 0, 0, 1, 1, 1, 1, 0],
        }
    )
    res = ate_visit(df_toy, treatment_col="treatment", visit_col="visit", churn_col="churn")

    assert pytest.approx(res["ate"], abs=1e-5) == 0.50
    assert pytest.approx(res["mean_treated"], abs=1e-5) == 0.75
    assert pytest.approx(res["mean_control"], abs=1e-5) == 0.25
    assert res["ols_ate"] == pytest.approx(0.50, abs=1e-5)
    assert res["cross_check_verified"]

    # Churn scale sign-flipped
    churn_scale = res["churn_scale"]
    assert pytest.approx(churn_scale["ate"], abs=1e-5) == -0.50
    assert pytest.approx(churn_scale["mean_treated"], abs=1e-5) == 0.25
    assert pytest.approx(churn_scale["mean_control"], abs=1e-5) == 0.75


def test_ate_secondary_outcomes():
    """Verify secondary outcomes (conversion, spend) ATE computation."""
    df_toy = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 0, 0, 0],
            "conversion": [1, 0, 1, 0, 0, 0],
            "spend": [50.0, 0.0, 70.0, 0.0, 0.0, 0.0],
        }
    )
    sec_res = ate_secondary_outcomes(
        df_toy, outcomes=["conversion", "spend"], treatment_col="treatment"
    )
    assert len(sec_res) == 2

    conv_res = [r for r in sec_res if r["outcome"] == "conversion"][0]
    spend_res = [r for r in sec_res if r["outcome"] == "spend"][0]

    assert conv_res["ate"] > 0
    assert spend_res["ate"] > 0
    assert pytest.approx(conv_res["ols_ate"], abs=1e-5) == conv_res["ate"]
    assert pytest.approx(spend_res["ols_ate"], abs=1e-5) == spend_res["ate"]


def test_compute_smd_known_toy_values():
    """Verify SMD calculation correctly detects balanced and imbalanced covariates."""
    df_smd = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "balanced_num": [2.0, 4.0, 2.0, 4.0, 3.0, 3.0, 3.0, 3.0],  # smd = 0
            "imbalanced_num": [10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0],  # large smd
        }
    )
    smd_res = compute_smd(
        df_smd,
        covariate_cols=["balanced_num", "imbalanced_num"],
        treatment_col="treatment",
    )

    balanced_row = smd_res[smd_res["covariate"] == "balanced_num"].iloc[0]
    imbalanced_row = smd_res[smd_res["covariate"] == "imbalanced_num"].iloc[0]

    assert pytest.approx(balanced_row["smd"], abs=1e-5) == 0.0
    assert not balanced_row["is_imbalanced"]
    assert imbalanced_row["abs_smd"] > 0.1
    assert imbalanced_row["is_imbalanced"]


def test_evaluate_treatment_breakdown(sample_config: Config):
    """Verify 3-arm treatment allocation breakdown."""
    df = load_hillstrom(sample_config)
    breakdown = evaluate_treatment_breakdown(df)

    assert len(breakdown) == 5
    arms = breakdown["Arm / Segment"].tolist()
    assert "Control (No E-Mail)" in arms
    assert "Treated (Mens E-Mail)" in arms
    assert "Treated (Womens E-Mail)" in arms
    assert "TOTAL TREATED (Combined)" in arms
    assert "TOTAL POPULATION" in arms


def test_evaluate_overlap():
    """Verify propensity overlap function returns valid scores and diagnostics."""
    np.random.seed(42)
    n = 300
    df_synth = pd.DataFrame(
        {
            "x1": np.random.normal(0, 1, n),
            "x2": np.random.binomial(1, 0.5, n),
            "cat": np.random.choice(["Urban", "Suburban", "Rural"], n),
            "treatment": np.random.binomial(1, 0.67, n),
        }
    )
    overlap = evaluate_overlap(
        df_synth, covariate_cols=["x1", "x2", "cat"], treatment_col="treatment"
    )

    assert 0.0 < overlap["min_propensity"] < 1.0
    assert 0.0 < overlap["max_propensity"] < 1.0
    assert 0.5 < overlap["mean_propensity"] < 0.8
    assert overlap["common_support_satisfied"]
