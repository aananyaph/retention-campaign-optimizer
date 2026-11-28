# Randomized Controlled Trial (RCT) Integrity Validation Summary

**Dataset**: Kevin Hillstrom MineThatData E-Mail Analytics Data Mining Challenge
**Total Sample Size**: 64,000 observations
**Treatment Definition**: `segment != 'No E-Mail'` (Mens or Womens email campaign)
**Primary Outcome**: `visit` (Binary: 1 if customer visited within 2 weeks, 0 otherwise)
**Proxy Churn**: `churn = 1 - visit` (Binary: 1 if customer failed to visit within 2 weeks)

---

## 1. Treatment Allocation (3-Arm View)
- **Overall Treatment Rate**: `0.6671` (66.71%)
- **Treated Observations**: `42,694` (Mens: `21,307`, Womens: `21,387`)
- **Control Observations**: `21,306` (No E-Mail)
- **Empirical Check**: Target design was 1/3 No E-Mail, 1/3 Mens E-Mail, 1/3 Womens E-Mail. Empirically confirmed at ~66.71% treatment rate.

---

## 2. Average Treatment Effects (ATE) & Robust Cross-Check

| Outcome | Type | Treated Mean | Control Mean | ATE (Welch) | Welch SE | 95% CI | p-value | OLS HC3 ATE | OLS HC3 SE | Robust Cross-Check |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **visit** | Primary | 0.1670 | 0.1062 | **+0.0609** | 0.00278 | [0.0554, 0.0663] | 0.00e+00 | +0.0609 | 0.00278 | PASS |
| **churn** | Proxy Target | 0.8330 | 0.8938 | **-0.0609** | 0.00278 | [-0.0663, -0.0554] | 0.00e+00 | -0.0609 | 0.00278 | PASS |
| **conversion** | Post-Treatment | 0.0107 | 0.0057 | **+0.0050** | 0.00072 | [0.0035, 0.0064] | 5.04e-12 | +0.0050 | 0.00072 | PASS |
| **spend** | Post-Treatment | $1.2496 | $0.6528 | **+$0.5968** | 0.11256 | [$0.3762, $0.8174] | 1.15e-07 | +$0.5968 | 0.11256 | PASS |

*Methodological note: Welch difference in means and heteroskedasticity-robust OLS (HC3) estimates are in exact agreement ($|\Delta| < 10^-5$), confirming estimate stability.*

---

## 3. Covariate Balance (Standardized Mean Differences)
- **Balance Threshold**: `|SMD| > 0.1`
- **Covariates Tested**: 18
- **Imbalanced Covariates**: `0`
- **Maximum |SMD| Observed**: `0.0153`
- **Love Plot**: Saved to `reports/figures/love_plot.png`.

---

## 4. Common Support & Overlap
- **Propensity Range**: `[0.6515, 0.7185]`
- **Mean Propensity**: `0.6671` (std: `0.0059`)
- **Common Support**: Strictly within $(0.05, 0.95)$, confirming complete overlap without near-deterministic assignment.
- **Overlap Plot**: Saved to `reports/figures/propensity_overlap.png`.

---

## 5. RCT Integrity Verdict
**Do RCT assumptions hold?**: **YES**

**Findings**:
1. Random assignment achieved perfect covariate balance across arms (max |SMD| = `0.0153` << 0.10).
2. Complete common support overlap confirmed across the propensity score distribution.
3. Primary intervention demonstrates a statistically significant visit lift of `+6.09%` ($p < 10^-15$).
