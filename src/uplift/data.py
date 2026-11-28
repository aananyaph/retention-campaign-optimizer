"""Data acquisition, validation, and transformation for Hillstrom RCT dataset.

Provides:
- download_hillstrom(): Downloads raw dataset with failover mirrors and caching.
- load_hillstrom(): Loads and validates schema, constructs treatment and churn proxy,
  and reports duplicate rows.
"""

import logging
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from uplift.config import Config, load_config

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS: List[str] = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "visit",
    "conversion",
    "spend",
]


def download_hillstrom(config: Optional[Config] = None, force_download: bool = False) -> Path:
    """Download Hillstrom dataset with mirror failover and local caching.

    Primary URL: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv

    Args:
        config: Application configuration. If None, loads default config.
        force_download: If True, re-download even if local cached file exists.

    Returns:
        Path to cached raw CSV file.

    Raises:
        RuntimeError: If all URLs and mirrors fail to download.
    """
    if config is None:
        config = load_config()

    target_path = Path(config.paths.raw_data_file)
    if target_path.exists() and not force_download:
        logger.info(f"Using cached raw dataset: {target_path}")
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)

    urls_to_try = [
        config.data.url,
        "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        "http://minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    ] + config.data.mirrors

    # Deduplicate preserving order
    seen = set()
    unique_urls = []
    for u in urls_to_try:
        if u and u not in seen:
            seen.add(u)
            unique_urls.append(u)

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    last_error: Optional[Exception] = None
    for url in unique_urls:
        try:
            logger.info(f"Attempting download from: {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
                content = response.read()
                if len(content) < 1000:
                    raise ValueError(
                        f"Downloaded content suspiciously small ({len(content)} bytes)"
                    )
                with open(target_path, "wb") as f:
                    f.write(content)
            logger.info(f"Successfully downloaded {len(content)} bytes to {target_path}")
            return target_path
        except urllib.error.HTTPError as he:
            deny_reason = he.headers.get("x-deny-reason", "None")
            logger.warning(
                f"HTTPError for {url}: {he.code} {he.reason} (x-deny-reason: {deny_reason})"
            )
            last_error = he
        except Exception as e:
            logger.warning(f"Failed to download from {url}: {e}")
            last_error = e

    raise RuntimeError(
        f"All download attempts failed! Last error: {last_error}.\n"
        f"Network / Sandbox note: If the host is blocked by network sandbox, please either allow the domain "
        f"or manually place the CSV file at:\n"
        f"{target_path.resolve()}\n"
        f"Source URL: {config.data.url}"
    )


def load_hillstrom(config: Optional[Config] = None, force_download: bool = False) -> pd.DataFrame:
    """Load, clean, and validate Hillstrom RCT dataset.

    Performs:
    - Download / cache verification (~64,000 rows expected).
    - Verification of required schema columns.
    - Duplicate rows inspection and reporting.
    - Construction of binary treatment = (segment != 'No E-Mail').astype(int).
    - Construction of proxy churn = 1 - visit.
    - Preserves original 'segment' column for 3-arm view.
    - Assigns unique integer 'customer_id' (0 .. N-1).
    - Validates binary outcomes (treatment, churn, visit, conversion in {0, 1}).
    - Verifies absence of nulls in key columns.

    Args:
        config: Application configuration. If None, loads default config.
        force_download: Re-download raw data if True.

    Returns:
        Transformed pandas DataFrame.
    """
    if config is None:
        config = load_config()

    csv_path = download_hillstrom(config, force_download=force_download)
    df = pd.read_csv(csv_path)

    # 1. Schema check
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Hillstrom dataset missing required columns: {missing_cols}")

    # 2. Row count check (~64,000 expected)
    n_rows = len(df)
    if not (60000 <= n_rows <= 70000):
        logger.warning(f"Row count {n_rows} outside expected bounds (~64,000)")

    # 3. Duplicate check and reporting
    dup_count = int(df.duplicated().sum())
    logger.info(
        f"Duplicate rows check: {dup_count} exact duplicate rows identified among raw features."
    )
    # Hillstrom dataset has discrete consumer profile attributes, so identical covariate profiles
    # naturally occur. We report this without silently dropping observations.

    # 4. Construct customer_id identifier
    id_col = config.columns.id_col
    if id_col not in df.columns:
        df.insert(0, id_col, np.arange(len(df), dtype=np.int64))

    # 5. Clean string formatting
    for str_col in ["segment", "channel", "zip_code", "history_segment"]:
        if str_col in df.columns and df[str_col].dtype in (object, "string"):
            df[str_col] = df[str_col].astype(str).str.strip()

    # 6. Construct binary treatment
    # segment: 'Mens E-Mail', 'Womens E-Mail', 'No E-Mail'
    t_col = config.columns.treatment_col
    df[t_col] = (df[config.columns.raw_segment_col] != "No E-Mail").astype(int)

    # 7. Construct churn proxy (1 - visit)
    churn_col = config.columns.churn_col
    visit_col = config.columns.raw_visit_col
    df[churn_col] = (1 - df[visit_col]).astype(int)

    # 8. Construct customer_value column
    val_source = config.columns.customer_value_source
    val_col = config.columns.customer_value_col
    if val_source not in df.columns:
        raise ValueError(f"Customer value source column '{val_source}' not in DataFrame")
    df[val_col] = df[val_source].astype(float)

    # 9. Validate binary values
    for b_col in [t_col, churn_col, visit_col, config.columns.raw_conversion_col]:
        unique_vals = set(df[b_col].dropna().unique())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Column '{b_col}' contains non-binary values: {unique_vals}")

    # 10. Check nulls in critical columns
    critical_cols = [
        id_col,
        t_col,
        churn_col,
        val_col,
        visit_col,
        config.columns.raw_segment_col,
        config.columns.raw_conversion_col,
        config.columns.raw_spend_col,
    ]
    null_counts = df[critical_cols].isnull().sum()
    if null_counts.any():
        raise ValueError(
            f"Null values detected in critical columns:\n{null_counts[null_counts > 0]}"
        )

    logger.info(
        f"Successfully loaded and validated Hillstrom dataset ({len(df):,} rows, {df.shape[1]} columns)."
    )
    return df


# Backwards compatibility aliases
download_dataset = download_hillstrom
load_raw_data = load_hillstrom


def clean_and_transform_data(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Transform raw DataFrame into cleaned schema (backwards compatibility)."""
    return load_hillstrom(config)
