# Randomized Controlled Trial (RCT) Integrity Validation Summary

**Dataset**: Kevin Hillstrom MineThatData E-Mail Analytics Data Mining Challenge  
**Total Sample Size**: 64,000 observations  
**Treatment Definition**: `segment != 'No E-Mail'` (Mens or Womens email campaign)  
**Primary Outcome**: `visit` (Binary: 1 if customer visited within 2 weeks, 0 otherwise)  
**Proxy Churn**: `churn = 1 - visit` (Binary: 1 if customer failed to visit, 0 otherwise)  

---

## 1. Treatment Allocation
- **Overall Treatment Rate**: `0.6671` (66.71%)
- **Treated Observations**: `42,694`
- **Control Observations**: `21,306`
- **Segment Breakdown**:
  - `No E-Mail` (Control): `21,306` (33.29%)
  - `Mens E-Mail` (Treated): `21,307` (33.29%)
  - `Womens E-Mail` (Treated): `21,387` (33.42%)

Design assignment is 1/3 No E-Mail, 1/3 Mens E-Mail, and 1/3 Womens E-Mail. Combined treatment rate is exactly ~2/3 (66.67%).

---

## 2. Average Treatment Effects (ATE)

| Outcome Variable | Type | Treated Mean | Control Mean | ATE | SE | 95% Confidence Interval | p-value | Statistically Significant |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **visit** | Primary Outcome | 0.1670 | 0.1062 | **+0.0609** | 0.00278 | [0.0554, 0.0663] | 0.00e+00 | Yes (p < 0.001) |
| **conversion** | Post-Treatment Secondary | 0.0107 | 0.0057 | **+0.0050** | 0.00072 | [0.0035, 0.0064] | 5.04e-12 | Yes (p < 0.001) |
| **spend** | Post-Treatment Secondary | $1.2496 | $0.6528 | **+$0.5968** | 0.11256 | [$0.3762, $0.8174] | 1.15e-07 | Yes (p < 0.001) |

*Note: In terms of proxy churn (`1 - visit`), the ATE on churn is `-0.0609`, confirming email intervention significantly reduces customer churn (increases site engagement).*

---

## 3. Covariate Balance (Standardized Mean Differences)
- **Threshold**: `|SMD| > 0.1` indicates meaningful covariate imbalance.
- **Covariates Tested**: 18 (including one-hot levels).
- **Imbalanced Covariates**: `0`
- **Maximum |SMD| Observed**: `0.0153` (well below the 0.10 threshold and below 0.05 strict threshold).
- **Love Plot**: Saved to `reports/figures/love_plot.png`.

---

## 4. Common Support & Propensity Overlap
- **Propensity Score Model**: Logistic Regression predicting treatment from all pre-treatment covariates.
- **Estimated Propensity Range**: `[0.6515, 0.7185]`
- **Mean Propensity Score**: `0.6671` (Standard Deviation: `0.0059`)
- **Common Support Assessment**: Propensity scores are tightly concentrated around the 2/3 design allocation (`0.6671`) with no values approaching 0 or 1. Common support / positivity assumption holds strongly across all covariate strata.
- **Overlap Plot**: Saved to `reports/figures/propensity_overlap.png`.

---

## 5. RCT Integrity Verdict
**Do RCT assumptions hold?**: **YES**

**Empirical Evidence**:
1. **Unconfoundedness / Random Assignment**: All covariate Standardized Mean Differences are below `0.0153 < 0.10`, indicating identical baseline covariate distributions across treated and control arms.
2. **Positivity / Overlap**: All propensity scores lie strictly in `[0.6515, 0.7185]`, ensuring complete overlap with no deterministic treatment assignment.
3. **SUTVA**: Email campaign delivery to one customer does not plausibly alter another customer's browsing behavior in this large-scale consumer e-commerce setting.
