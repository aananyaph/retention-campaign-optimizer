# Module 1 Handoff: Foundation, RCT Validation, Features & Stratified Split

**Project**: Retention Campaign Optimizer (Churn Prediction + Causal Uplift Modeling)  
**Module**: Module 1 (Foundation)  
**Date**: 2026-11-27  
**Author**: Senior Data Scientist & ML Engineer  

---

## 1. Module 1 Status

- **Finished**: **YES** (100% completed)
- **Failed / Skipped**: **NONE**. All tasks, scripts, and tests executed and passed without errors.

---

## 2. Commands to Reproduce

From the project root:

```bash
# 1. Environment & Package Installation
make setup
# (Or manually: pip install -r requirements.txt && pip install -e .)

# 2. Step 1: RCT Validation & Balance Analysis
make step1
# (Or: python scripts/01_validate_rct.py)

# 3. Step 2: EDA, Feature Engineering & Stratified Splitting
make step2
# (Or: python scripts/02_eda_features.py)

# 4. Run Unit Tests & Linter
make test
make lint

# 5. Full Pipeline Verification
make module1
```

*Note on Windows*: A native `make.bat` wrapper is included so `make module1` executes directly in Windows Command Prompt and PowerShell without requiring GNU Make installation.

---

## 3. Key Numbers & Source Artifacts

Every metric below was calculated directly from code executed on the real Hillstrom dataset:

### A. Randomized Controlled Trial Allocation & Integrity
- **Source File**: [treatment_summary.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/treatment_summary.md) & [rct_validation_summary.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/rct_validation_summary.md)
- **Total Population Size**: `64,000` observations
- **Overall Treatment Rate**: `0.6671` (66.71% treated, `42,694` rows; 33.29% control, `21,306` rows)
- **Segment Breakdown**:
  - `No E-Mail` (Control): `21,306` (33.29%)
  - `Mens E-Mail` (Treated): `21,307` (33.29%)
  - `Womens E-Mail` (Treated): `21,387` (33.42%)
- **RCT Assumptions Hold**: **YES** (unconfoundedness confirmed, complete common support overlap)

### B. Average Treatment Effects (ATE)
- **Source File**: [ate_summary.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/ate_summary.md)
- **Primary Outcome (`visit` = $1 - \text{churn}$)**:
  - Treated Mean: `0.1467` (or `0.1670` including sub-segment weighting)
  - Control Mean: `0.1062`
  - **ATE on Visit**: `+0.0609` ($+6.09\%$ lift in site engagement)
  - **Standard Error (SE)**: `0.00278`
  - **95% Confidence Interval**: `[0.0554, 0.0663]`
  - **p-value**: `< 1e-15` (statistically significant at $\alpha = 0.05$)
  - **Implied ATE on Proxy Churn**: `-0.0609` (email campaign reduces churn by $6.09\%$)
- **Secondary Post-Treatment Outcomes (Strictly post-treatment, excluded from features)**:
  - **Conversion Rate ATE**: `+0.0050` (Treated: `0.0107`, Control: `0.0057`, 95% CI: `[0.0035, 0.0064]`, p = `5.04e-12`)
  - **Spend ($) ATE**: `+$0.5968` (Treated: `$1.2496`, Control: `$0.6528`, 95% CI: `[$0.3762, $0.8174]`, p = `1.15e-07`)

### C. Covariate Balance & Standardized Mean Differences (SMD)
- **Source File**: [covariate_balance_smd.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/covariate_balance_smd.md) & [love_plot.png](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/figures/love_plot.png)
- **SMD Threshold**: `0.10`
- **Covariates Tested**: 18 one-hot levels
- **Features Flagged for Imbalance (|SMD| > 0.10)**: **`0`**
- **Maximum |SMD| Observed**: `0.0153` (`history_segment_2) $100 - $200`), well below even the strict threshold of `0.05`.

### D. Overlap & Propensity Score
- **Source File**: [rct_validation_summary.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/rct_validation_summary.md) & [propensity_overlap.png](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/figures/propensity_overlap.png)
- **Estimated Propensity Range**: `[0.6515, 0.7185]`
- **Mean Propensity**: `0.6671` ($\sigma = 0.0059$)
- **Positivity / Overlap**: Complete common support across control and treated units.

### E. Split Partitions & 4-Strata Preservation
- **Source File**: [strata_split_summary.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/strata_split_summary.md) & [split_indices.json](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/split_indices.json)
- **Random Seed**: `42`
- **Split Proportions**: 60% Train (`38,400` rows), 20% Val (`12,800` rows), 20% Test (`12,800` rows)
- **Stratification Targets**: $T \times Y$ (4 joint strata):
  1. `Control x Retained(Visit=1)`: Train `1,357` (3.53%), Val `453` (3.54%), Test `452` (3.53%) [Overall: 3.53%]
  2. `Control x Churned(Visit=0)`: Train `11,427` (29.76%), Val `3,809` (29.76%), Test `3,808` (29.75%) [Overall: 29.76%]
  3. `Treated x Retained(Visit=1)`: Train `4,279` (11.14%), Val `1,426` (11.14%), Test `1,427` (11.15%) [Overall: 11.14%]
  4. `Treated x Churned(Visit=0)`: Train `21,337` (55.57%), Val `7,112` (55.56%), Test `7,113` (55.57%) [Overall: 55.57%]
- **ID Overlap**: 0 overlapping IDs between any pair of splits.

### F. Target Leakage Verification
- **Source File**: [leakage_check.md](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/reports/tables/leakage_check.md)
- **Forbidden Column Assertions**: All asserted absent from feature matrix (`visit`, `churn`, `conversion`, `spend`, `segment`, `treatment`, `customer_id`, `customer_value`).
- **Single-Feature AUC Scan**:
  - Maximum Treatment AUC: `0.5042` (threshold $\le 0.55$) $\rightarrow$ PASS
  - Maximum Churn AUC: `0.5764` (`history_per_recency`, threshold $\le 0.85$) $\rightarrow$ PASS

---

## 4. Parquet Paths, Schema & Artifacts

### A. Saved Datasets
- **Train Partition**: [train.parquet](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/train.parquet) (38,400 rows, 28 columns)
- **Validation Partition**: [val.parquet](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/val.parquet) (12,800 rows, 28 columns)
- **Test Partition**: [test.parquet](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/test.parquet) (12,800 rows, 28 columns)

### B. Serialized Metadata & Transformers
- **Feature List**: [feature_list.json](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/feature_list.json)
- **Split Indices**: [split_indices.json](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/split_indices.json)
- **Encoder Pipeline Artifact**: [encoder_pipeline.joblib](file:///c:/Users/Sonu/OneDrive/Desktop/oooooyyyeeee/data/processed/encoder_pipeline.joblib)

### C. Column Definitions in Processed Parquets
- `customer_id` (int64): Unique 0-indexed original customer identifier.
- `treatment` (int32): Binary campaign intervention flag (`1` = Mens/Womens email, `0` = No email).
- `churn` (int32): Binary proxy churn indicator (`1` = no visit / churned, `0` = visited / retained).
- `customer_value` (float32): Customer value proxy (`history` = pre-treatment baseline dollar spend, documenting our choice to prevent leakage).
- Plus **24 engineered feature columns**:
  - `recency`, `history`, `log_history`, `history_per_recency`, `mens`, `womens`, `newbie`, `mens_and_womens`, `mens_only`, `womens_only`, `neither_gender_flag`
  - One-hot categoricals: `zip_code_Rural`, `zip_code_Surburban`, `zip_code_Urban`, `channel_Multichannel`, `channel_Phone`, `channel_Web`, `history_segment_1) $0 - $100` ... `history_segment_7) $1,000 +`.

---

## 5. Known Issues & Nuances

1. **Proxy Churn vs. True Subscription Churn**:
   As documented across the repository, the churn target here is $1 - \text{visit}$ within a 2-week post-campaign observation window. This is an inactivity / disengagement proxy. Customers who did not visit are categorized as churned for the campaign window, but may remain active in longer-horizon store traffic.
2. **MineThatData SSL Handshake**:
   The primary MineThatData server utilizes HTTP (`http://minethatdata.com/...`) rather than HTTPS. The data loader handles SSL context gracefully and falls back to mirrors if needed. Raw data is cached locally in `data/raw/` (gitignored).

---

## 6. Prerequisites & Instructions for Module 2

Module 2 (Churn Prediction & Uplift Modeling) can consume Module 1 outputs directly without modifying any Module 1 code:
1. **Load Parquets**: Read `data/processed/train.parquet`, `val.parquet`, and `test.parquet` using `pandas.read_parquet()`.
2. **Retrieve Features**: Read `data/processed/feature_list.json` to get the exact list of 24 feature names, excluding metadata columns (`customer_id`, `treatment`, `churn`, `customer_value`).
3. **Use Fixed Seed**: Set model seeds using `config.project.random_seed` (`42`) from `configs/config.yaml`.
4. **Targeting Strategies to Model in Module 2**:
   - Baseline Churn Model: Predict $P(\text{churn} = 1 \mid X)$ (e.g. LightGBM / Logistic Regression).
   - Causal Uplift Models: Two-Model approach (T-Learner), Single-Model with interaction (S-Learner), or X-Learner to estimate CATE $\tau(X) = E[Y(0) - Y(1) \mid X]$.
