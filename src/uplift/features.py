"""Feature engineering, leakage verification, and stratified splitting.

Module ensures:
- Strict train/val/test splitting BEFORE any encoder fitting.
- Stratification across treatment x outcome (4 strata).
- Pre-treatment feature engineering (recency, spending velocity, interaction flags).
- Leakage assertions (post-treatment outcomes, treatment indicator, IDs forbidden from X).
- Single-feature AUC scan to detect target leakage or assignment bias.
- Serializing feature list and train-fitted transformers.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from uplift.config import Config

logger = logging.getLogger(__name__)

FORBIDDEN_COLUMNS: Set[str] = {
    "conversion",
    "spend",
    "visit",
    "churn",
    "segment",
    "treatment",
    "customer_id",
    "customer_value",
}


def stratified_split(
    df: pd.DataFrame, config: Config
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train, val, and test partitions stratified by treatment x churn.

    Split proportions are specified in config.split (default 60/20/20).
    Stratification preserves proportions across the 4 joint strata:
        (Treatment=0, Churn=0), (Treatment=0, Churn=1),
        (Treatment=1, Churn=0), (Treatment=1, Churn=1).

    Args:
        df: Input cleaned DataFrame.
        config: Application configuration.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    treatment_col = config.columns.treatment_col
    churn_col = config.columns.churn_col
    id_col = config.columns.id_col
    seed = config.project.random_seed

    train_ratio = config.split.train_ratio
    val_ratio = config.split.val_ratio
    test_ratio = config.split.test_ratio

    # Joint stratum definition
    strata = df[treatment_col].astype(str) + "_" + df[churn_col].astype(str)

    # First split: train vs (val + test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=seed,
        stratify=strata,
        shuffle=True,
    )

    # Second split: val vs test (proportional within temp)
    temp_strata = temp_df[treatment_col].astype(str) + "_" + temp_df[churn_col].astype(str)
    relative_test_ratio = test_ratio / temp_ratio

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_strata,
        shuffle=True,
    )

    # Verify no overlap in IDs
    train_ids = set(train_df[id_col])
    val_ids = set(val_df[id_col])
    test_ids = set(test_df[id_col])

    assert len(train_ids.intersection(val_ids)) == 0, (
        "Train and Val split have overlapping customer IDs!"
    )
    assert len(train_ids.intersection(test_ids)) == 0, (
        "Train and Test split have overlapping customer IDs!"
    )
    assert len(val_ids.intersection(test_ids)) == 0, (
        "Val and Test split have overlapping customer IDs!"
    )

    # Verify stratum proportions
    total_len = len(df)
    for name, split_data, exp_ratio in [
        ("Train", train_df, train_ratio),
        ("Val", val_df, val_ratio),
        ("Test", test_df, test_ratio),
    ]:
        actual_ratio = len(split_data) / total_len
        assert abs(actual_ratio - exp_ratio) < 0.01, (
            f"{name} split ratio mismatch: expected ~{exp_ratio}, got {actual_ratio:.4f}"
        )

        # Check treatment rate balance across splits
        t_rate = split_data[treatment_col].mean()
        overall_t_rate = df[treatment_col].mean()
        assert abs(t_rate - overall_t_rate) < 0.015, (
            f"{name} treatment rate deviated too much: {t_rate:.4f} vs overall {overall_t_rate:.4f}"
        )

    logger.info(
        f"Stratified split complete: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )
    return train_df.copy(), val_df.copy(), test_df.copy()


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features strictly from pre-treatment raw variables.

    Derived features:
    - log_history: log1p(history) to compress heavy dollar spend tail.
    - history_per_recency: history / (recency + 1.0) as spending velocity.
    - mens_and_womens: cross-category shopping interaction (mens * womens).
    - mens_only: mens == 1 and womens == 0.
    - womens_only: womens == 1 and mens == 0.
    - neither_gender_flag: mens == 0 and womens == 0.

    Args:
        df: DataFrame containing raw features.

    Returns:
        DataFrame with raw and derived features.
    """
    out = df.copy()

    # Pre-treatment monetary transformations
    out["log_history"] = np.log1p(np.maximum(out["history"].values, 0.0))
    out["history_per_recency"] = out["history"].values / (out["recency"].values + 1.0)

    # Category interactions
    mens_val = out["mens"].values.astype(int)
    womens_val = out["womens"].values.astype(int)

    out["mens_and_womens"] = (mens_val * womens_val).astype(int)
    out["mens_only"] = ((mens_val == 1) & (womens_val == 0)).astype(int)
    out["womens_only"] = ((womens_val == 1) & (mens_val == 0)).astype(int)
    out["neither_gender_flag"] = ((mens_val == 0) & (womens_val == 0)).astype(int)

    return out


@dataclass
class FittedEncoderPipeline:
    """Stores fitted encoders and feature metadata."""

    categorical_cols: List[str]
    numeric_cols: List[str]
    one_hot_encoder: OneHotEncoder
    scaler: StandardScaler
    feature_names: List[str]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform input DataFrame using fitted encoders and scalers."""
        df_derived = derive_features(df)

        # Encode categoricals
        cat_data = df_derived[self.categorical_cols].astype(str)
        cat_encoded = self.one_hot_encoder.transform(cat_data)
        cat_feature_names = self.one_hot_encoder.get_feature_names_out(
            self.categorical_cols
        ).tolist()

        # Scale numerics
        num_data = df_derived[self.numeric_cols].values
        num_scaled = self.scaler.transform(num_data)

        # Combine
        combined_matrix = np.hstack([num_scaled, cat_encoded])
        all_features = self.numeric_cols + cat_feature_names

        res_df = pd.DataFrame(combined_matrix, columns=all_features, index=df.index)
        return res_df


def fit_feature_pipeline(
    train_df: pd.DataFrame,
    categorical_cols: Optional[List[str]] = None,
    numeric_cols: Optional[List[str]] = None,
) -> FittedEncoderPipeline:
    """Fit encoders and scalers strictly on training partition.

    Args:
        train_df: Training DataFrame.
        categorical_cols: Categorical columns to encode.
        numeric_cols: Numeric columns to scale.

    Returns:
        FittedEncoderPipeline ready for transform.
    """
    if categorical_cols is None:
        categorical_cols = ["zip_code", "channel", "history_segment"]
    if numeric_cols is None:
        numeric_cols = [
            "recency",
            "history",
            "log_history",
            "history_per_recency",
            "mens",
            "womens",
            "newbie",
            "mens_and_womens",
            "mens_only",
            "womens_only",
            "neither_gender_flag",
        ]

    train_derived = derive_features(train_df)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ohe.fit(train_derived[categorical_cols].astype(str))

    scaler = StandardScaler()
    scaler.fit(train_derived[numeric_cols].values)

    cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
    feature_names = numeric_cols + cat_feature_names

    return FittedEncoderPipeline(
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        one_hot_encoder=ohe,
        scaler=scaler,
        feature_names=feature_names,
    )


def assert_no_leakage(feature_cols: List[str]) -> None:
    """Assert that no forbidden or post-treatment columns are present in features.

    Raises:
        AssertionError: If any forbidden column is found.
    """
    for col in feature_cols:
        col_lower = col.lower()
        for forbidden in FORBIDDEN_COLUMNS:
            if col_lower == forbidden or col_lower.startswith(f"{forbidden}_"):
                raise AssertionError(
                    f"Leakage detected! Column '{col}' matches forbidden entity '{forbidden}'"
                )


def run_leakage_and_auc_scan(
    features_df: pd.DataFrame,
    treatment: pd.Series,
    churn: pd.Series,
    visit: pd.Series,
    conversion: pd.Series,
    spend: pd.Series,
) -> pd.DataFrame:
    """Scan all features for potential target leakage or assignment bias.

    Computes single-feature ROC AUC against treatment and churn.
    Flags features where:
        - Treatment AUC deviates significantly from 0.50 (e.g. |AUC - 0.5| > 0.05 indicates non-random assignment)
        - Churn AUC is suspiciously predictive (e.g. AUC > 0.85 or perfect separation)

    Args:
        features_df: Matrix of transformed features.
        treatment: Binary treatment vector.
        churn: Binary churn outcome vector.
        visit: Binary visit outcome vector.
        conversion: Post-treatment conversion vector.
        spend: Post-treatment spend vector.

    Returns:
        DataFrame containing AUC results and risk flags for each feature.
    """
    assert_no_leakage(features_df.columns.tolist())

    results = []
    for col in features_df.columns:
        vals = features_df[col].values
        # If constant column, AUC is undefined / 0.5
        if np.all(vals == vals[0]):
            auc_t, auc_c = 0.5, 0.5
        else:
            try:
                auc_t = float(roc_auc_score(treatment, vals))
                # Map to [0.5, 1.0] discrimination scale
                auc_t_sym = max(auc_t, 1.0 - auc_t)
            except Exception:
                auc_t_sym = 0.5

            try:
                auc_c = float(roc_auc_score(churn, vals))
                auc_c_sym = max(auc_c, 1.0 - auc_c)
            except Exception:
                auc_c_sym = 0.5

        # Flags
        flag_treatment = auc_t_sym > 0.55
        flag_churn = auc_c_sym > 0.85

        risk_level = "SAFE"
        if flag_treatment and flag_churn:
            risk_level = "CRITICAL_SUSPECT"
        elif flag_treatment:
            risk_level = "WARNING_TREATMENT_IMBALANCE"
        elif flag_churn:
            risk_level = "WARNING_HIGH_CHURN_PREDICTION"

        results.append(
            {
                "feature": col,
                "treatment_auc": round(auc_t_sym, 4),
                "churn_auc": round(auc_c_sym, 4),
                "risk_level": risk_level,
                "flag_treatment": flag_treatment,
                "flag_churn": flag_churn,
            }
        )

    return pd.DataFrame(results).sort_values(by="churn_auc", ascending=False).reset_index(drop=True)


def build_and_save_processed_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Config,
) -> Dict[str, Any]:
    """Fit feature pipeline on train, transform all splits, and save parquet artifacts.

    Saves:
        - data/processed/train.parquet
        - data/processed/val.parquet
        - data/processed/test.parquet
        - data/processed/feature_list.json
        - data/processed/encoder_pipeline.joblib

    Each parquet file contains:
        original row id + transformed features + treatment + churn + customer_value

    Returns:
        Dictionary with paths and feature count metadata.
    """
    # Fit strictly on train
    pipeline = fit_feature_pipeline(train_df)

    # Transform all splits
    X_train = pipeline.transform(train_df)
    X_val = pipeline.transform(val_df)
    X_test = pipeline.transform(test_df)

    # Assert no leakage in feature matrix
    assert_no_leakage(X_train.columns.tolist())

    # Metadata columns to attach to parquets
    id_col = config.columns.id_col
    t_col = config.columns.treatment_col
    churn_col = config.columns.churn_col
    val_col = config.columns.customer_value_col

    def _assemble_split_df(split_raw: pd.DataFrame, x_split: pd.DataFrame) -> pd.DataFrame:
        meta_df = pd.DataFrame(
            {
                id_col: split_raw[id_col].values,
                t_col: split_raw[t_col].values.astype(np.int32),
                churn_col: split_raw[churn_col].values.astype(np.int32),
                val_col: split_raw[val_col].values.astype(np.float32),
            },
            index=split_raw.index,
        )
        return pd.concat([meta_df, x_split], axis=1)

    processed_train = _assemble_split_df(train_df, X_train)
    processed_val = _assemble_split_df(val_df, X_val)
    processed_test = _assemble_split_df(test_df, X_test)

    # Ensure output dir exists
    out_dir = Path(config.paths.processed_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    test_path = out_dir / "test.parquet"

    processed_train.to_parquet(train_path, index=False)
    processed_val.to_parquet(val_path, index=False)
    processed_test.to_parquet(test_path, index=False)

    # Save feature list
    feature_list = pipeline.feature_names
    feat_list_path = Path(config.paths.feature_list_file)
    with open(feat_list_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_features": len(feature_list),
                "features": feature_list,
                "metadata_columns": [id_col, t_col, churn_col, val_col],
                "customer_value_source": config.columns.customer_value_source,
            },
            f,
            indent=2,
        )

    # Save encoder pipeline artifact
    artifact_path = Path(config.paths.encoder_artifact_file)
    joblib.dump(pipeline, artifact_path)

    logger.info(f"Processed parquets saved to {out_dir} with {len(feature_list)} features.")

    return {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "test_path": str(test_path),
        "feature_list_path": str(feat_list_path),
        "artifact_path": str(artifact_path),
        "n_features": len(feature_list),
        "train_rows": len(processed_train),
        "val_rows": len(processed_val),
        "test_rows": len(processed_test),
    }
