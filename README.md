# Retention Campaign Optimizer

> **Causal Uplift Modeling & Churn Prevention System**  
> *Module 1: Foundation, Data Acquisition, RCT Validation, Feature Engineering, and Stratified Splitting.*

---

## Problem Statement

Traditional customer retention campaigns often target customers with the highest predicted churn risk or blanket-target entire customer segments. However, both approaches are economically inefficient:
1. **Targeting by Churn Risk**: Focuses on customers who may be "Lost Causes" (who will churn regardless of intervention) or "Sleeping Dogs" (where contacting them actually triggers negative reactions).
2. **Targeting All Customers**: Incurs unnecessary promotional spend on "Sure Things" (customers who would engage without any email outreach).

The **Retention Campaign Optimizer** utilizes causal inference and uplift modeling to estimate Individual Treatment Effects (ITE) and optimize marketing return-on-investment (ROI) by targeting *Persuadables*—customers whose retention probability increases specifically as a result of campaign contact.

Module 1 establishes the foundational data pipelines, validates randomized controlled trial (RCT) balance, engineers leakage-safe pre-treatment features, and creates stratified train/validation/test partitions.

---

## Critical Note on the Churn Proxy

> [!WARNING]
> **Proxy Churn vs. True Subscription Churn**  
> In the Kevin Hillstrom E-Commerce Email Analytics RCT dataset, the recorded outcome is whether a customer visited the site (`visit = 1`) within two weeks of receiving an email campaign.  
> Here, **`churn` is modeled as `1 - visit`** (i.e. failure to visit the online store).  
> **This is an engagement/activity proxy, not true subscription cancellation or contract termination.** Customers who do not visit during this two-week window have disengaged from the campaign window, but have not necessarily terminated an account. All uplift calculations and downstream targeting policies must be understood in this context.

---

## Dataset Description

The dataset comes from the **Kevin Hillstrom MineThatData E-Mail Analytics Data Mining Challenge** (~64,000 customers).

### Raw Columns
- `recency`: Months since the customer's last purchase before the campaign.
- `history_segment`: Dollar spend category in the preceding year.
- `history`: Actual dollar amount spent in the preceding year.
- `mens`: Binary indicator (1 if customer purchased Men's merchandise in past year, 0 otherwise).
- `womens`: Binary indicator (1 if customer purchased Women's merchandise in past year, 0 otherwise).
- `zip_code`: Categorical classification (`Urban`, `Suburban`, `Rural`).
- `newbie`: Binary indicator (1 for customers new in the past 12 months).
- `channel`: Acquisition/purchase channel (`Web`, `Phone`, `Multichannel`).
- `segment`: RCT treatment arm (`Mens E-Mail`, `Womens E-Mail`, `No E-Mail`).
- `visit`: Binary post-treatment outcome (1 if visited site within 2 weeks).
- `conversion`: Binary post-treatment outcome (1 if purchased within 2 weeks).
- `spend`: Continuous post-treatment dollar spend.

### Treatment & Target Construction
- **Binary Treatment ($T$)**: `treatment = 1` if `segment != "No E-Mail"` (i.e., customer received either Mens or Womens email), and `0` for control (`No E-Mail`).
- **Binary Churn Proxy ($Y$)**: `churn = 1 - visit` (`1` = no visit / churned, `0` = visited / retained).
- **Customer Value Proxy**: Defaults to `history` (pre-treatment historical spend) to avoid target leakage while providing customer value weighting for policy evaluation in later modules.

---

## How to Run Module 1

### 1. Setup Environment
```bash
# Using Makefile
make setup

# Or manually
python -m venv .venv
source .venv/bin/activate  # Or on Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### 2. Run Step 1: Data Acquisition & RCT Validation
```bash
python scripts/01_validate_rct.py
# Or: make step1
```
Downloads data to `data/raw/`, checks schema, computes ATE on visit, conversion, and spend, calculates Standardized Mean Differences (SMD), generates Love Plot (`reports/figures/love_plot.png`), evaluates propensity overlap, and exports summary tables to `reports/tables/`.

### 3. Run Step 2: EDA, Feature Engineering & Stratified Splitting
```bash
python scripts/02_eda_features.py
# Or: make step2
```
Splits data (60% Train, 20% Val, 20% Test) stratified across the 4 $(T, Y)$ strata before fitting encoders. Fits encoders strictly on Train, generates EDA figures in `reports/figures/`, performs single-feature AUC leakage scan in `reports/tables/leakage_check.md`, and serializes `train.parquet`, `val.parquet`, `test.parquet`, and `feature_list.json` in `data/processed/`.

### 4. Run Tests & Linter
```bash
pytest tests/ -v
ruff check src/ scripts/ tests/
# Or full check:
make module1
```
