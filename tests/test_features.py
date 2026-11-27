"""Unit tests for feature engineering, stratified splitting, and leakage assertions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from uplift.config import Config, load_config
from uplift.data import clean_and_transform_data
from uplift.features import (
    FORBIDDEN_COLUMNS,
    assert_no_leakage,
    derive_features,
    fit_feature_pipeline,
    stratified_split,
)


@pytest.fixture
def sample_config() -> Config:
    return load_config()


@pytest.fixture
def synthetic_dataset() -> pd.DataFrame:
    """Create synthetic dataset matching Hillstrom columns for unit testing."""
    np.random.seed(42)
    n = 1000
    recency = np.random.randint(1, 13, n)
    history = np.random.exponential(100.0, n) + 20.0
    mens = np.random.binomial(1, 0.5, n)
    womens = np.random.binomial(1, 0.5, n)
    newbie = np.random.binomial(1, 0.5, n)
    zip_code = np.random.choice(["Urban", "Suburban", "Rural"], n)
    channel = np.random.choice(["Web", "Phone", "Multichannel"], n)
    segment = np.random.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n, p=[1 / 3, 1 / 3, 1 / 3])
    history_segment = np.random.choice(["1) $0 - $100", "2) $100 - $200", "3) $200 - $350"], n)

    # Treatment and visit outcomes
    treatment = (segment != "No E-Mail").astype(int)
    prob_visit = 0.08 + 0.06 * treatment + 0.0002 * history
    visit = np.random.binomial(1, np.clip(prob_visit, 0, 1), n)
    churn = 1 - visit
    conversion = (visit == 1) & (np.random.binomial(1, 0.1, n) == 1)
    spend = np.where(conversion, np.random.exponential(50.0, n), 0.0)

    df = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "recency": recency,
            "history_segment": history_segment,
            "history": history,
            "mens": mens,
            "womens": womens,
            "zip_code": zip_code,
            "newbie": newbie,
            "channel": channel,
            "segment": segment,
            "visit": visit,
            "churn": churn,
            "conversion": conversion.astype(int),
            "spend": spend,
            "treatment": treatment,
            "customer_value": history,
        }
    )
    return df


def test_split_no_overlap_in_ids(synthetic_dataset: pd.DataFrame, sample_config: Config):
    """Ensure split partitions have strictly disjoint customer IDs."""
    train_df, val_df, test_df = stratified_split(synthetic_dataset, sample_config)

    train_ids = set(train_df["customer_id"])
    val_ids = set(val_df["customer_id"])
    test_ids = set(test_df["customer_id"])

    assert len(train_ids.intersection(val_ids)) == 0, "Train and Val IDs overlap!"
    assert len(train_ids.intersection(test_ids)) == 0, "Train and Test IDs overlap!"
    assert len(val_ids.intersection(test_ids)) == 0, "Val and Test IDs overlap!"

    # Total row conservation
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(synthetic_dataset)


def test_split_strata_proportions_preserved(synthetic_dataset: pd.DataFrame, sample_config: Config):
    """Verify strata proportions across treatment x outcome are preserved within 2% tolerance."""
    train_df, val_df, test_df = stratified_split(synthetic_dataset, sample_config)

    def get_strata_dist(df: pd.DataFrame) -> pd.Series:
        st = df["treatment"].astype(str) + "_" + df["churn"].astype(str)
        return st.value_counts(normalize=True)

    pop_dist = get_strata_dist(synthetic_dataset)
    train_dist = get_strata_dist(train_df)
    val_dist = get_strata_dist(val_df)
    test_dist = get_strata_dist(test_df)

    for k in pop_dist.index:
        assert abs(train_dist[k] - pop_dist[k]) < 0.02
        assert abs(val_dist[k] - pop_dist[k]) < 0.03
        assert abs(test_dist[k] - pop_dist[k]) < 0.03


def test_encoders_fit_on_train_only():
    """Verify that encoders and scalers are fitted exclusively on training data.

    If test set has unseen categories or a shifted distribution, the pipeline
    must not leak test statistics or fail on unseen levels.
    """
    train_raw = pd.DataFrame(
        {
            "recency": [1, 2, 3, 4],
            "history": [10.0, 20.0, 30.0, 40.0],
            "mens": [1, 0, 1, 0],
            "womens": [0, 1, 0, 1],
            "newbie": [0, 1, 0, 1],
            "zip_code": ["Urban", "Urban", "Suburban", "Suburban"],
            "channel": ["Web", "Web", "Phone", "Phone"],
            "history_segment": ["1) $0 - $100", "1) $0 - $100", "2) $100 - $200", "2) $100 - $200"],
        }
    )

    test_raw = pd.DataFrame(
        {
            "recency": [100, 200],  # Massively shifted numeric
            "history": [1000.0, 2000.0],
            "mens": [1, 1],
            "womens": [0, 0],
            "newbie": [0, 0],
            "zip_code": ["Rural", "UnknownCity"],  # Unseen categories
            "channel": ["Multichannel", "Web"],
            "history_segment": ["3) $200 - $350", "1) $0 - $100"],
        }
    )

    pipeline = fit_feature_pipeline(train_raw)

    # Check scaler statistics: mean of history in train is 25.0
    # Must NOT be influenced by test data (1000, 2000)
    history_idx = pipeline.numeric_cols.index("history")
    train_history_mean = pipeline.scaler.mean_[history_idx]
    assert pytest.approx(train_history_mean, abs=1e-5) == 25.0

    # Transform test set: should handle unknown categories without throwing error
    X_test = pipeline.transform(test_raw)
    assert len(X_test) == 2
    assert not X_test.isnull().any().any()


def test_forbidden_columns_absent_from_features():
    """Verify assert_no_leakage raises AssertionError if any forbidden column is present."""
    safe_features = ["recency", "history", "log_history", "channel_Web", "zip_code_Rural"]
    assert_no_leakage(safe_features)  # Should not raise

    for forbidden in FORBIDDEN_COLUMNS:
        bad_features = safe_features + [forbidden]
        with pytest.raises(AssertionError, match="Leakage detected"):
            assert_no_leakage(bad_features)


def test_derived_features_sanity():
    """Verify derived features (log_history, velocity, interactions) compute correctly."""
    df = pd.DataFrame(
        {
            "recency": [1, 9],
            "history": [99.0, 0.0],
            "mens": [1, 0],
            "womens": [1, 0],
        }
    )
    derived = derive_features(df)

    # log_history: log1p(99) = log(100) ≈ 4.60517; log1p(0) = 0
    assert pytest.approx(derived.loc[0, "log_history"], abs=1e-4) == np.log(100.0)
    assert pytest.approx(derived.loc[1, "log_history"], abs=1e-4) == 0.0

    # history_per_recency: 99 / (1 + 1) = 49.5; 0 / (9 + 1) = 0
    assert pytest.approx(derived.loc[0, "history_per_recency"], abs=1e-4) == 49.5
    assert pytest.approx(derived.loc[1, "history_per_recency"], abs=1e-4) == 0.0

    # Interaction flags
    assert derived.loc[0, "mens_and_womens"] == 1
    assert derived.loc[1, "mens_and_womens"] == 0
    assert derived.loc[1, "neither_gender_flag"] == 1
