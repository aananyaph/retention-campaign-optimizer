"""Data acquisition, transformation, and RCT balance validation.

Handles:
- Downloading raw Kevin Hillstrom email RCT dataset with fallback mirrors and local caching.
- Enforcing schema and dtypes.
- Constructing binary treatment flag (segment != "No E-Mail") and churn proxy (1 - visit).
- Statistical tests: Average Treatment Effect (ATE), Standardized Mean Differences (SMD),
  and propensity score estimation.
"""

import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from uplift.config import Config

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


def download_dataset(config: Config, force_download: bool = False) -> Path:
    """Download Hillstrom dataset with mirror failover and local caching.

    Args:
        config: Application configuration.
        force_download: If True, re-download even if local cached file exists.

    Returns:
        Path to cached raw CSV file.

    Raises:
        RuntimeError: If all URLs and mirrors fail to download.
    """
    target_path = Path(config.paths.raw_data_file)
    if target_path.exists() and not force_download:
        logger.info(f"Using cached raw dataset: {target_path}")
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)

    urls_to_try = [config.data.url] + config.data.mirrors
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    last_error: Optional[Exception] = None
    for url in urls_to_try:
        if not url:
            continue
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
        except Exception as e:
            logger.warning(f"Failed to download from {url}: {e}")
            last_error = e

    raise RuntimeError(
        f"All download attempts failed! Last error: {last_error}.\n"
        f"Manual fallback: Please download the Kevin Hillstrom dataset and place it at:\n"
        f"{target_path.resolve()}\n"
        f"Source URL: {config.data.url}"
    )


def load_raw_data(config: Config, force_download: bool = False) -> pd.DataFrame:
    """Load raw dataset from cache or download if missing, checking schema.

    Args:
        config: Application configuration.
        force_download: If True, re-download raw file.

    Returns:
        Raw pandas DataFrame.
    """
    csv_path = download_dataset(config, force_download=force_download)
    df = pd.read_csv(csv_path)

    # Validate expected columns are present
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset is missing required columns: {missing_cols}")

    return df


def clean_and_transform_data(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Clean data, enforce types, and construct treatment, churn, and value columns.

    Treatment definition:
        segment != "No E-Mail" -> binary int (1 = Mens E-Mail or Womens E-Mail, 0 = No E-Mail)

    Churn proxy definition:
        churn = 1 - visit (binary int, 1 = churned / did not visit, 0 = retained / visited)
        NOTE: This is an activity/engagement proxy, not true subscription cancellation.

    Customer value proxy:
        Specified by config.columns.customer_value_source ('history' or 'spend').
        Default is 'history' (pre-treatment historical spending) to avoid target leakage.

    Original row identifier:
        Assigns customer_id = 0 .. N-1 (or preserves index) to track individual customers.

    Args:
        df: Raw DataFrame.
        config: Application configuration.

    Returns:
        Transformed DataFrame.
    """
    data = df.copy()

    # Assign customer_id if not present
    id_col = config.columns.id_col
    if id_col not in data.columns:
        data.insert(0, id_col, np.arange(len(data), dtype=np.int64))

    # Strip string whitespaces
    for str_col in ["segment", "channel", "zip_code", "history_segment"]:
        if str_col in data.columns and data[str_col].dtype == object:
            data[str_col] = data[str_col].astype(str).str.strip()

    # Construct treatment: binary 1/0
    segment_col = config.columns.raw_segment_col
    data[config.columns.treatment_col] = (data[segment_col] != "No E-Mail").astype(int)

    # Construct churn proxy: 1 - visit
    visit_col = config.columns.raw_visit_col
    data[config.columns.churn_col] = (1 - data[visit_col]).astype(int)

    # Construct customer_value column
    value_source = config.columns.customer_value_source
    if value_source not in data.columns:
        raise ValueError(f"Customer value source column '{value_source}' not in DataFrame")
    data[config.columns.customer_value_col] = data[value_source].astype(float)

    # Verify key columns have no nulls
    critical_cols = [
        id_col,
        config.columns.treatment_col,
        config.columns.churn_col,
        config.columns.customer_value_col,
        visit_col,
        config.columns.raw_conversion_col,
        config.columns.raw_spend_col,
    ]
    null_counts = data[critical_cols].isnull().sum()
    if null_counts.any():
        raise ValueError(f"Null values found in critical columns:\n{null_counts[null_counts > 0]}")

    return data


def compute_ate(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str = "treatment",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute Average Treatment Effect (ATE) with standard error, 95% CI, and p-value.

    Using Welch's t-test (unpooled variances) for difference in means:
        ATE = mean(Y | T=1) - mean(Y | T=0)
        SE = sqrt(s1^2 / n1 + s0^2 / n0)

    Args:
        df: Input DataFrame containing outcome and treatment columns.
        outcome_col: Name of the outcome variable (e.g. 'visit', 'conversion', 'spend').
        treatment_col: Name of binary treatment variable.
        alpha: Significance level for two-tailed confidence interval (default: 0.05).

    Returns:
        Dictionary with:
            outcome, n_treated, n_control, mean_treated, mean_control,
            ate, se, ci_lower, ci_upper, p_value, z_or_t_stat
    """
    treated = df.loc[df[treatment_col] == 1, outcome_col].dropna().astype(float)
    control = df.loc[df[treatment_col] == 0, outcome_col].dropna().astype(float)

    n1, n0 = len(treated), len(control)
    if n1 < 2 or n0 < 2:
        raise ValueError(f"Insufficient sample size: treated={n1}, control={n0}")

    m1, m0 = float(treated.mean()), float(control.mean())
    v1, v0 = float(treated.var(ddof=1)), float(control.var(ddof=1))

    ate = m1 - m0
    se = float(np.sqrt(v1 / n1 + v0 / n0))

    # Degrees of freedom via Welch-Satterthwaite
    num = (v1 / n1 + v0 / n0) ** 2
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
    df_welch = num / denom if denom > 0 else (n1 + n0 - 2)

    t_stat = ate / se if se > 0 else 0.0
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=df_welch)))

    crit_val = float(stats.t.ppf(1 - alpha / 2, df=df_welch))
    ci_lower = ate - crit_val * se
    ci_upper = ate + crit_val * se

    return {
        "outcome": outcome_col,
        "n_treated": n1,
        "n_control": n0,
        "mean_treated": m1,
        "mean_control": m0,
        "ate": ate,
        "se": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "t_stat": t_stat,
        "df": df_welch,
    }


def compute_smd(
    df: pd.DataFrame,
    covariate_cols: List[str],
    treatment_col: str = "treatment",
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) for covariates across treatment arms.

    Categorical variables are one-hot encoded before SMD computation.
    For variable X:
        SMD = (mean_treated - mean_control) / sqrt((var_treated + var_control) / 2)

    Standard threshold: |SMD| > 0.1 indicates meaningful covariate imbalance.

    Args:
        df: Input DataFrame.
        covariate_cols: List of covariate columns to evaluate.
        treatment_col: Name of binary treatment column.

    Returns:
        DataFrame indexed by covariate name with columns:
            mean_treated, mean_control, smd, abs_smd, is_imbalanced
    """
    sub_df = df[covariate_cols + [treatment_col]].copy()

    # One-hot encode object and category columns
    cat_cols = sub_df.select_dtypes(
        include=["object", "category", "string", "str"]
    ).columns.tolist()
    if cat_cols:
        encoded = pd.get_dummies(sub_df[cat_cols], drop_first=False, dtype=float)
        numeric_cols = [c for c in covariate_cols if c not in cat_cols]
        analysis_df = pd.concat([sub_df[numeric_cols], encoded], axis=1)
    else:
        analysis_df = sub_df[covariate_cols].astype(float)

    t_mask = (sub_df[treatment_col] == 1).values
    c_mask = (sub_df[treatment_col] == 0).values

    results = []
    for col in analysis_df.columns:
        x_t = analysis_df.loc[t_mask, col].values
        x_c = analysis_df.loc[c_mask, col].values

        m_t, m_c = float(np.mean(x_t)), float(np.mean(x_c))
        v_t, v_c = float(np.var(x_t, ddof=1)), float(np.var(x_c, ddof=1))

        pooled_sd = np.sqrt((v_t + v_c) / 2.0)
        if pooled_sd > 1e-12:
            smd_val = (m_t - m_c) / pooled_sd
        else:
            # Fall back to overall sample standard deviation if within-group variance is zero
            tot_sd = float(np.std(analysis_df[col].values, ddof=1))
            if tot_sd > 1e-12:
                smd_val = (m_t - m_c) / tot_sd
            else:
                smd_val = 0.0

        results.append(
            {
                "covariate": col,
                "mean_treated": m_t,
                "mean_control": m_c,
                "smd": smd_val,
                "abs_smd": abs(smd_val),
                "is_imbalanced": abs(smd_val) > 0.1,
            }
        )

    smd_df = pd.DataFrame(results).sort_values(by="abs_smd", ascending=False).reset_index(drop=True)
    return smd_df


def fit_propensity_score(
    df: pd.DataFrame,
    covariate_cols: List[str],
    treatment_col: str = "treatment",
    random_state: int = 42,
) -> np.ndarray:
    """Estimate propensity scores P(Treatment=1 | X) using logistic regression.

    Args:
        df: Input DataFrame.
        covariate_cols: Covariates used to predict treatment assignment.
        treatment_col: Binary treatment column.
        random_state: Random state seed.

    Returns:
        Array of estimated propensity scores for each row.
    """
    sub_df = df[covariate_cols].copy()
    cat_cols = sub_df.select_dtypes(
        include=["object", "category", "string", "str"]
    ).columns.tolist()
    if cat_cols:
        encoded = pd.get_dummies(sub_df[cat_cols], drop_first=True, dtype=float)
        numeric_cols = [c for c in covariate_cols if c not in cat_cols]
        X = pd.concat([sub_df[numeric_cols], encoded], axis=1)
    else:
        X = sub_df.astype(float)

    y = df[treatment_col].values

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X, y)
    propensities = model.predict_proba(X)[:, 1]
    return propensities
