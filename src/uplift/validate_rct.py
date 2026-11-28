"""Randomized Controlled Trial (RCT) validation, balance diagnostics, and treatment effects.

Provides:
- ate_visit(): Average Treatment Effect on site visit with Welch t-test and OLS HC3 robust
  SE cross-check, with reporting on the flipped churn scale.
- ate_secondary_outcomes(): ATE on post-treatment secondary outcomes (conversion, spend).
- compute_smd(): Standardized Mean Differences across treatment arms for all covariates.
- generate_love_plot(): Love plot visualization of covariate balance.
- evaluate_overlap(): Propensity score distribution and common support validation.
- evaluate_treatment_breakdown(): 3-arm (Mens, Womens, Control) and binary treatment allocation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def ate_visit(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    visit_col: str = "visit",
    churn_col: str = "churn",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute Average Treatment Effect (ATE) on visit with OLS HC3 robust cross-check.

    Computes:
    1. Difference in sample means: E[visit | T=1] - E[visit | T=0]
    2. Welch's t-test standard error, confidence interval, and p-value.
    3. OLS regression with HC3 robust standard errors as an analytical cross-check.
    4. Sign-flipped metrics on the proxy churn scale (churn = 1 - visit).

    Args:
        df: Input DataFrame.
        treatment_col: Binary treatment column (1 = email, 0 = no email).
        visit_col: Primary visit outcome (1 = visited, 0 = did not visit).
        churn_col: Churn proxy outcome (1 - visit).
        alpha: Significance level for two-sided confidence intervals (default 0.05).

    Returns:
        Dictionary containing Welch and OLS HC3 estimates for visit and churn.
    """
    treated_visit = df.loc[df[treatment_col] == 1, visit_col].dropna().values.astype(float)
    control_visit = df.loc[df[treatment_col] == 0, visit_col].dropna().values.astype(float)

    n1, n0 = len(treated_visit), len(control_visit)
    if n1 < 2 or n0 < 2:
        raise ValueError(f"Insufficient sample size: treated={n1}, control={n0}")

    m1, m0 = float(np.mean(treated_visit)), float(np.mean(control_visit))
    v1, v0 = float(np.var(treated_visit, ddof=1)), float(np.var(control_visit, ddof=1))

    # 1. Welch's difference in means
    welch_ate = m1 - m0
    welch_se = float(np.sqrt(v1 / n1 + v0 / n0))

    # Welch-Satterthwaite degrees of freedom
    num = (v1 / n1 + v0 / n0) ** 2
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
    df_welch = num / denom if denom > 0 else (n1 + n0 - 2)

    t_stat = welch_ate / welch_se if welch_se > 0 else 0.0
    welch_p = float(2 * (1 - stats.t.cdf(abs(t_stat), df=df_welch)))
    crit_val = float(stats.t.ppf(1 - alpha / 2, df=df_welch))
    welch_ci_lower = welch_ate - crit_val * welch_se
    welch_ci_upper = welch_ate + crit_val * welch_se

    # 2. OLS regression with robust (HC3) standard errors
    x_mat = sm.add_constant(df[treatment_col].values.astype(float))
    y_vec = df[visit_col].values.astype(float)
    ols_res = sm.OLS(y_vec, x_mat).fit(cov_type="HC3")

    ols_ate = float(ols_res.params[1])
    ols_se = float(ols_res.bse[1])
    ols_p = float(ols_res.pvalues[1])
    ols_ci = ols_res.conf_int(alpha=alpha)[1].tolist()
    ols_ci_lower = float(ols_ci[0])
    ols_ci_upper = float(ols_ci[1])

    # 3. Cross-check verification
    discrepancy_ate = abs(welch_ate - ols_ate)
    discrepancy_se = abs(welch_se - ols_se)
    # Point estimates must be mathematically identical (diff < 1e-5).
    # In large samples (N > 1000), leverage h_ii -> 0 so Welch SE and HC3 SE agree within 1e-3.
    se_threshold = 1e-3 if len(df) >= 1000 else 0.25
    cross_check_ok = bool(discrepancy_ate < 1e-5 and discrepancy_se < se_threshold)
    logger.info(
        f"ATE Visit: Welch={welch_ate:.5f} (SE={welch_se:.5f}), OLS-HC3={ols_ate:.5f} (SE={ols_se:.5f})"
    )

    # 4. Report on churn scale (sign flipped: churn = 1 - visit)
    # ATE_churn = -ATE_visit
    churn_ate = -welch_ate
    churn_se = welch_se
    churn_ci_lower = -welch_ci_upper
    churn_ci_upper = -welch_ci_lower

    return {
        "outcome": "visit",
        "n_treated": n1,
        "n_control": n0,
        "mean_treated": m1,
        "mean_control": m0,
        # Welch estimates
        "ate": welch_ate,
        "se": welch_se,
        "ci_lower": welch_ci_lower,
        "ci_upper": welch_ci_upper,
        "p_value": welch_p,
        "t_stat": t_stat,
        "df_welch": df_welch,
        # OLS HC3 cross-check estimates
        "ols_ate": ols_ate,
        "ols_se": ols_se,
        "ols_ci_lower": ols_ci_lower,
        "ols_ci_upper": ols_ci_upper,
        "ols_p_value": ols_p,
        "cross_check_verified": cross_check_ok,
        # Churn scale metrics (sign-flipped)
        "churn_scale": {
            "outcome": "churn (proxy: 1 - visit)",
            "mean_treated": 1.0 - m1,
            "mean_control": 1.0 - m0,
            "ate": churn_ate,
            "se": churn_se,
            "ci_lower": churn_ci_lower,
            "ci_upper": churn_ci_upper,
            "p_value": welch_p,
        },
    }


def ate_secondary_outcomes(
    df: pd.DataFrame,
    outcomes: Optional[List[str]] = None,
    treatment_col: str = "treatment",
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Compute ATE with Welch and OLS HC3 for secondary post-treatment outcomes.

    Default outcomes: 'conversion' (binary order placed), 'spend' (continuous dollar revenue).

    Args:
        df: Input DataFrame.
        outcomes: List of outcome column names.
        treatment_col: Name of treatment column.
        alpha: Significance level.

    Returns:
        List of result dictionaries per outcome.
    """
    if outcomes is None:
        outcomes = ["conversion", "spend"]

    results = []
    x_mat = sm.add_constant(df[treatment_col].values.astype(float))

    for out in outcomes:
        t_vals = df.loc[df[treatment_col] == 1, out].dropna().values.astype(float)
        c_vals = df.loc[df[treatment_col] == 0, out].dropna().values.astype(float)

        n1, n0 = len(t_vals), len(c_vals)
        m1, m0 = float(np.mean(t_vals)), float(np.mean(c_vals))
        v1, v0 = float(np.var(t_vals, ddof=1)), float(np.var(c_vals, ddof=1))

        welch_ate = m1 - m0
        welch_se = float(np.sqrt(v1 / n1 + v0 / n0))

        # Welch-Satterthwaite df
        num = (v1 / n1 + v0 / n0) ** 2
        denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
        df_w = num / denom if denom > 0 else (n1 + n0 - 2)
        welch_p = float(2 * (1 - stats.t.cdf(abs(welch_ate / welch_se), df=df_w)))
        crit = float(stats.t.ppf(1 - alpha / 2, df=df_w))

        # OLS HC3
        y_vec = df[out].values.astype(float)
        ols_res = sm.OLS(y_vec, x_mat).fit(cov_type="HC3")
        ols_ate = float(ols_res.params[1])
        ols_se = float(ols_res.bse[1])
        ols_p = float(ols_res.pvalues[1])
        ols_ci = ols_res.conf_int(alpha=alpha)[1].tolist()

        results.append(
            {
                "outcome": out,
                "n_treated": n1,
                "n_control": n0,
                "mean_treated": m1,
                "mean_control": m0,
                "ate": welch_ate,
                "se": welch_se,
                "ci_lower": welch_ate - crit * welch_se,
                "ci_upper": welch_ate + crit * welch_se,
                "p_value": welch_p,
                "ols_ate": ols_ate,
                "ols_se": ols_se,
                "ols_ci_lower": float(ols_ci[0]),
                "ols_ci_upper": float(ols_ci[1]),
                "ols_p_value": ols_p,
            }
        )

    return results


def compute_smd(
    df: pd.DataFrame,
    covariate_cols: List[str],
    treatment_col: str = "treatment",
    smd_threshold: float = 0.1,
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) for all covariates across treatment arms.

    For covariate X:
        SMD = (mean_treated - mean_control) / sqrt((var_treated + var_control) / 2)

    Flags covariates where |SMD| > smd_threshold (standard: 0.10).

    Args:
        df: Input DataFrame.
        covariate_cols: List of covariate names to evaluate.
        treatment_col: Treatment column.
        smd_threshold: Imbalance threshold (default 0.10).

    Returns:
        DataFrame sorted by absolute SMD.
    """
    sub_df = df[covariate_cols + [treatment_col]].copy()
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
            tot_sd = float(np.std(analysis_df[col].values, ddof=1))
            smd_val = (m_t - m_c) / tot_sd if tot_sd > 1e-12 else 0.0

        results.append(
            {
                "covariate": col,
                "mean_treated": m_t,
                "mean_control": m_c,
                "smd": smd_val,
                "abs_smd": abs(smd_val),
                "is_imbalanced": bool(abs(smd_val) > smd_threshold),
            }
        )

    smd_df = pd.DataFrame(results).sort_values(by="abs_smd", ascending=False).reset_index(drop=True)
    return smd_df


def generate_love_plot(
    smd_df: pd.DataFrame,
    output_path: Path,
    threshold: float = 0.1,
) -> None:
    """Generate and save Love Plot of absolute covariate balance across treatment arms."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_smd = smd_df.sort_values(by="abs_smd", ascending=True)

    plt.figure(figsize=(10, 8), dpi=300)
    y_pos = np.arange(len(sorted_smd))
    colors = ["#d9534f" if val > threshold else "#2b6cb0" for val in sorted_smd["abs_smd"]]

    plt.barh(y_pos, sorted_smd["abs_smd"], color=colors, height=0.6, alpha=0.85)
    plt.axvline(
        x=threshold,
        color="#d9534f",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold (|SMD| = {threshold})",
    )
    plt.axvline(
        x=0.05,
        color="#f0ad4e",
        linestyle=":",
        linewidth=1.2,
        label="Strict Threshold (|SMD| = 0.05)",
    )
    plt.yticks(y_pos, sorted_smd["covariate"], fontsize=9)
    plt.xlabel("Absolute Standardized Mean Difference (|SMD|)", fontsize=11, fontweight="bold")
    plt.title(
        "Love Plot: Covariate Balance Across Treatment Arms (Hillstrom RCT)",
        fontsize=13,
        fontweight="bold",
    )
    plt.legend(loc="lower right")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info(f"Saved Love Plot to {output_path}")


def evaluate_overlap(
    df: pd.DataFrame,
    covariate_cols: List[str],
    treatment_col: str = "treatment",
    random_state: int = 42,
    output_plot_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Estimate propensity scores and evaluate common support overlap.

    Args:
        df: Input DataFrame.
        covariate_cols: Covariates for propensity model.
        treatment_col: Treatment column.
        random_state: Random state seed.
        output_plot_path: Optional path to save overlap histogram.

    Returns:
        Dictionary with propensity summary statistics and overlap status.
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

    p_min = float(np.min(propensities))
    p_max = float(np.max(propensities))
    p_mean = float(np.mean(propensities))
    p_std = float(np.std(propensities))

    if output_plot_path is not None:
        output_plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(9, 5), dpi=300)
        plt.hist(
            propensities[y == 0],
            bins=50,
            density=True,
            alpha=0.6,
            color="#2b6cb0",
            label=f"Control (N={np.sum(y == 0):,})",
            edgecolor="white",
        )
        plt.hist(
            propensities[y == 1],
            bins=50,
            density=True,
            alpha=0.5,
            color="#e28743",
            label=f"Treated (N={np.sum(y == 1):,})",
            edgecolor="white",
        )
        plt.axvline(
            x=p_mean,
            color="#2d3748",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean Propensity ({p_mean:.3f})",
        )
        plt.xlabel("Estimated Propensity Score P(Treatment=1 | X)", fontsize=11, fontweight="bold")
        plt.ylabel("Density", fontsize=11, fontweight="bold")
        plt.title(
            "Propensity Score Distribution & Common Support Overlap", fontsize=13, fontweight="bold"
        )
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_plot_path)
        plt.close()
        logger.info(f"Saved Overlap Plot to {output_plot_path}")

    return {
        "min_propensity": p_min,
        "max_propensity": p_max,
        "mean_propensity": p_mean,
        "std_propensity": p_std,
        "common_support_satisfied": bool(0.05 < p_min and p_max < 0.95),
        "propensities": propensities,
    }


def evaluate_treatment_breakdown(
    df: pd.DataFrame,
    segment_col: str = "segment",
    treatment_col: str = "treatment",
) -> pd.DataFrame:
    """Breakdown treatment allocation overall and across 3 experimental arms."""
    total_n = len(df)
    counts = df[segment_col].value_counts().to_dict()
    shares = (df[segment_col].value_counts(normalize=True) * 100).to_dict()

    rows = [
        {
            "Arm / Segment": "Control (No E-Mail)",
            "Segment Code": "No E-Mail",
            "Count": counts.get("No E-Mail", 0),
            "Share (%)": round(shares.get("No E-Mail", 0.0), 2),
            "Treated Flag": 0,
        },
        {
            "Arm / Segment": "Treated (Mens E-Mail)",
            "Segment Code": "Mens E-Mail",
            "Count": counts.get("Mens E-Mail", 0),
            "Share (%)": round(shares.get("Mens E-Mail", 0.0), 2),
            "Treated Flag": 1,
        },
        {
            "Arm / Segment": "Treated (Womens E-Mail)",
            "Segment Code": "Womens E-Mail",
            "Count": counts.get("Womens E-Mail", 0),
            "Share (%)": round(shares.get("Womens E-Mail", 0.0), 2),
            "Treated Flag": 1,
        },
        {
            "Arm / Segment": "TOTAL TREATED (Combined)",
            "Segment Code": "Mens + Womens",
            "Count": int(df[treatment_col].sum()),
            "Share (%)": round(float(df[treatment_col].mean()) * 100, 2),
            "Treated Flag": 1,
        },
        {
            "Arm / Segment": "TOTAL POPULATION",
            "Segment Code": "All",
            "Count": total_n,
            "Share (%)": 100.0,
            "Treated Flag": "-",
        },
    ]
    return pd.DataFrame(rows)


# Backwards compatibility alias
def compute_ate(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str = "treatment",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Backwards compatible compute_ate function."""
    if outcome_col == "visit":
        return ate_visit(df, treatment_col=treatment_col, visit_col=outcome_col, alpha=alpha)
    res_list = ate_secondary_outcomes(
        df, outcomes=[outcome_col], treatment_col=treatment_col, alpha=alpha
    )
    return res_list[0]


def fit_propensity_score(
    df: pd.DataFrame,
    covariate_cols: List[str],
    treatment_col: str = "treatment",
    random_state: int = 42,
) -> np.ndarray:
    """Backwards compatible fit_propensity_score function."""
    res = evaluate_overlap(
        df, covariate_cols=covariate_cols, treatment_col=treatment_col, random_state=random_state
    )
    return res["propensities"]
