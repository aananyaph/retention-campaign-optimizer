# Target Leakage & Feature Integrity Verification

**Date**: 2026-11-27  
**Features Evaluated**: 24  
**Partition Used**: Train Partition (N=38,400)  

---

## 1. Forbidden Column Assertion Checklist

The following variables are strictly forbidden from the feature matrix $X$ and have been asserted:

| Forbidden Column | Description | Post-Treatment / Identifier | Present in Feature Matrix? | Status |
|:---|:---|:---:|:---:|:---:|
| `visit` | Primary outcome (1 - churn) | Yes (Outcome) | **NO** | PASS |
| `churn` | Primary proxy target | Yes (Target) | **NO** | PASS |
| `conversion` | Order placed | Yes (Post-Treatment) | **NO** | PASS |
| `spend` | Post-treatment dollar revenue | Yes (Post-Treatment) | **NO** | PASS |
| `segment` | Raw campaign assignment code | Yes (Treatment) | **NO** | PASS |
| `treatment` | Binary intervention indicator | Yes (Treatment) | **NO** | PASS |
| `customer_id` | Row identifier | Neutral (Identifier) | **NO** | PASS |
| `customer_value` | Policy evaluation weighting | Pre/Post-Treatment | **NO** | PASS |

---

## 2. Single-Feature ROC AUC Discrimination Scan

Each feature in the engineered matrix is evaluated for univariate predictive power:
- **Treatment AUC**: Checks whether the feature predicts treatment assignment. Because treatment was randomized, AUC must remain near `0.50` (threshold: $\le 0.55$).
- **Churn AUC**: Checks whether the feature predicts proxy churn. Legitimate pre-treatment predictors have moderate predictive power ($0.50 - 0.70$). Any AUC $> 0.85$ or approaching $1.00$ indicates severe target leakage.

| Feature Name | Treatment AUC | Churn AUC | Risk Level | Assignment Imbalance Flag | Churn Leakage Flag |
|:---|:---:|:---:|:---:|:---:|:---:|
| `history_per_recency` | 0.5015 | 0.5764 | **SAFE** | False | False |
| `recency` | 0.5029 | 0.5627 | **SAFE** | False | False |
| `history` | 0.5001 | 0.5601 | **SAFE** | False | False |
| `log_history` | 0.5001 | 0.5601 | **SAFE** | False | False |
| `newbie` | 0.5009 | 0.5525 | **SAFE** | False | False |
| `mens_and_womens` | 0.5011 | 0.5455 | **SAFE** | False | False |
| `womens` | 0.5016 | 0.5408 | **SAFE** | False | False |
| `mens_only` | 0.5016 | 0.5408 | **SAFE** | False | False |
| `channel_Phone` | 0.5004 | 0.5367 | **SAFE** | False | False |
| `history_segment_1) $0 - $100` | 0.5027 | 0.5346 | **SAFE** | False | False |
| `zip_code_Rural` | 0.5012 | 0.5251 | **SAFE** | False | False |
| `channel_Web` | 0.5005 | 0.5221 | **SAFE** | False | False |
| `history_segment_4) $350 - $500` | 0.5009 | 0.5195 | **SAFE** | False | False |
| `history_segment_2) $100 - $200` | 0.5042 | 0.5195 | **SAFE** | False | False |
| `zip_code_Urban` | 0.5005 | 0.5172 | **SAFE** | False | False |
| `history_segment_3) $200 - $350` | 0.5022 | 0.5166 | **SAFE** | False | False |
| `channel_Multichannel` | 0.5001 | 0.5146 | **SAFE** | False | False |
| `zip_code_Surburban` | 0.5018 | 0.5079 | **SAFE** | False | False |
| `history_segment_5) $500 - $750` | 0.5001 | 0.5077 | **SAFE** | False | False |
| `history_segment_7) $1,000 +` | 0.5010 | 0.5055 | **SAFE** | False | False |
| `mens` | 0.5005 | 0.5048 | **SAFE** | False | False |
| `neither_gender_flag` | 0.5005 | 0.5048 | **SAFE** | False | False |
| `womens_only` | 0.5005 | 0.5048 | **SAFE** | False | False |
| `history_segment_6) $750 - $1,000` | 0.5007 | 0.5047 | **SAFE** | False | False |

---

## 3. Leakage & Overfitting Verdict
- **Features Flagged for Treatment Discrimination (|AUC - 0.5| > 0.05)**: `0`
- **Features Flagged for Suspicious Churn Prediction (AUC > 0.85)**: `0`
- **Max Churn AUC Observed**: `0.5764` (Feature: `history_per_recency`)
- **Max Treatment AUC Observed**: `0.5042`

**Final Verification**: **PASSED - ZERO LEAKAGE DETECTED**
