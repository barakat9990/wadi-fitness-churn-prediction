# Wadi Fitness — Membership Non-Renewal Prediction

**AE-201 Capstone | SDAIA Academy — AI Engineering Track**

## 1. Problem framing and business decision

Predict whether memberships expiring next month will not be renewed, and prioritize retention calls for members at risk. This is a binary classification task: `lapsed = 1` indicates non-renewal and `lapsed = 0` indicates renewal.

- **Prediction unit:** one membership expiry.
- **Prediction moment:** before the upcoming expiry month.
- **Eligible population:** all supplied membership expiry records are assumed eligible.
- **Decision:** whether to contact a member for retention.
- **Business assumptions:** SAR 25 per call, SAR 600 per lapse, 25% probability of preventing an otherwise expected lapse, and a monthly calling capacity of 20% of expiring memberships.

Expected incremental saving per contacted membership is `150 × p(lapse) − 25` SAR. The break-even probability is 25/150 = 0.1667. The policy ranks eligible records by predicted risk, applies the selected threshold, and respects the monthly capacity.

## 2. Dataset and data quality

The synthetic training dataset supplied for the capstone is stored as `gym_renewals.csv`. It contains 12,000 rows, 16 original columns, 2,936 distinct members and nine clubs, spanning January 2025 through June 2026.

There are no duplicate rows or duplicate row IDs. Age has 1,328 missing values (11.07%) and is excluded for data minimization. The development set contains 7,351 renewals (77.65%) and 2,116 lapses (22.35%).

Nine final input features: club, plan, joined channel, payment method, tenure, visits in the last and previous 30 days, price and complaints in the last 90 days. The target, row ID, member ID, expiry date, derived month, age and two outcome-derived fields are excluded from model inputs. Dates and member IDs are retained only where needed for splitting and evaluation.

## 3. Pipeline and chronological validation

Development: January 2025–February 2026 (9,467 rows). Final test: March–June 2026 (2,533 rows).

Four expanding chronological folds with a one-month gap support the future-month prediction use case:

| Fold | Training ends | Validation months | Training rows | Validation rows |
|---|---|---|---:|---:|
| 1 | May 2025 | Jul–Aug 2025 | 3,365 | 1,292 |
| 2 | Jul 2025 | Sep–Oct 2025 | 4,706 | 1,344 |
| 3 | Sep 2025 | Nov–Dec 2025 | 6,017 | 1,367 |
| 4 | Nov 2025 | Jan–Feb 2026 | 7,361 | 1,410 |

Numeric median imputation with missing-value indicators and categorical mode imputation with one-hot encoding are fitted on training rows only. Numeric scaling is applied for the linear model. Unknown categories are ignored by the encoder. The final models use the same validation rows. Returning members can appear across chronological folds, which reflects the intended deployment setting; this does not establish performance on wholly unseen members.

## 4. Leakage audit

Development-only cross-tabulation shows that every renewed record has an exit survey score of zero and every non-renewed record has a positive score. The survey therefore reveals the outcome.

The precomputed member lapse rate is outcome-derived: among 824 members with a single development record, it equals that record's label approximately 89.08% of the time. This is evidence of contamination by current or other outcomes, so it is unsafe as a prediction-time feature.

| Logistic regression audit | Mean validation ROC AUC | Fold SD |
|---|---:|---:|
| Both suspect fields included | 0.999943 | 0.000073 |
| Exit survey removed | 0.912290 | 0.005852 |
| Both fields removed | 0.778939 | 0.011494 |

Both fields are excluded from subsequent training. The inflated scores illustrate why leakage prevention is essential.

## 5. Baselines and model comparison

The no-action baseline uses the training prevalence as a constant score and makes no calls. The simple rule contacts members with five or fewer visits in the last 30 days, subject to the monthly capacity. The trained candidates are L2-regularized logistic regression (`C=0.1`) and histogram gradient boosting (120 iterations, 15 maximum leaf nodes, L2 regularization 2).

Mean ± sample standard deviation across four validation folds (model calls use the break-even threshold in this table):

| Model | Average precision | ROC AUC | Expected saving (SAR/expiry) |
|---|---:|---:|---:|
| No action | 0.2297 ± 0.0251 | 0.5000 ± 0.0000 | 0.00 ± 0.00 |
| Low visits rule | 0.4066 ± 0.0415 | 0.7215 ± 0.0132 | 8.63 ± 1.39 |
| Logistic regression | 0.5222 ± 0.0227 | 0.7789 ± 0.0115 | 10.47 ± 1.42 |
| Gradient boosting | 0.4853 ± 0.0378 | 0.7596 ± 0.0156 | 9.58 ± 1.30 |

Logistic regression achieved the highest mean average precision and ROC AUC. Its pooled validation Brier score (0.1453) and log loss (0.4483) were also lower than gradient boosting (0.1506 and 0.4641, respectively).

## 6. Threshold selection and decision policy

The threshold is selected by maximizing expected savings on pooled chronological validation predictions, subject to the 20% monthly call limit. The selected threshold for both original models is **0.318205**; ties in savings are resolved in favor of the higher threshold.

| Model | Coverage | Precision | Recall | Expected saving (SAR/expiry) |
|---|---:|---:|---:|---:|
| Logistic regression | 19.97% | 51.71% | 44.83% | 10.50 |
| Gradient boosting | 19.97% | 48.75% | 42.26% | 9.61 |

Precision–recall, calibration and threshold curves are generated in the notebook and saved under `results/`. The final threshold is frozen before the final test.

## 7. Error analysis and improvement experiment

Four plan slices were assessed on pooled validation predictions for logistic regression.

| Plan | Rows | Lapses | Coverage | Recall | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Annual | 1,364 | 289 | 19.87% | 42.21% | 13.86% |
| Monthly | 1,378 | 274 | 6.53% | 18.25% | 3.62% |
| Quarterly | 1,363 | 267 | 13.57% | 37.08% | 7.85% |
| Student | 1,308 | 417 | 40.90% | 69.06% | 27.72% |

Monthly memberships had the weakest recall; its approximate 95% Wilson interval is 14.12%–23.25%. Their average predicted risk (0.1409) was below their observed validation lapse rate (19.88%), although this comparison alone does not establish the cause of under-selection. The calling capacity is enforced across all plans per month, not separately per plan.

A controlled experiment added `visit_decline = visits_prev_30d - visits_last_30d` to the tree model, comparing before and after on the same validation folds.

| Plan | Tree recall before | Tree recall after | Change (percentage points) |
|---|---:|---:|---:|
| Annual | 37.72% | 40.14% | +2.42 |
| Monthly | 21.53% | 20.80% | −0.73 |
| Quarterly | 33.71% | 32.58% | −1.12 |
| Student | 64.51% | 66.43% | +1.92 |

The change does not consistently improve recall and does not improve the weakest tree slice. Additional AP, FPR and savings comparisons are generated in `results/slices_change.csv`.

## 8. Comparison with uncertainty

A paired member-level bootstrap (3,000 resamples, seed 42) compares challenger policies against logistic regression on matched validation rows. The predefined minimum worthwhile improvement is SAR 2 per expiry. The adoption rule requires the multiplicity-adjusted lower confidence bound to exceed that minimum.

| Challenger | Effect (SAR/expiry) | 95% CI | Adjusted lower bound |
|---|---:|---:|---:|
| Gradient boosting | −0.887 | [−1.513, −0.305] | −1.602 |
| Tree + visit decline | −0.610 | [−1.212, −0.028] | −1.296 |

Neither challenger meets the adoption criterion. **Retain logistic regression**. Intervals are conditional on validation-selected policies and do not capture all temporal or model-selection uncertainty.

## 9. Final test evaluation

The frozen logistic regression policy was fitted on development records through January 2026, withholding February as a gap, and evaluated on March–June 2026 (2,533 rows).

| Metric | Final test |
|---|---:|
| ROC AUC | 0.7559 |
| Average precision | 0.5488 |
| Brier score | 0.1804 |
| Threshold | 0.3182 |
| Contact coverage | 19.94% (505 calls) |
| Precision | 57.62% |
| Recall | 38.54% |
| False-positive rate | 12.04% |
| Expected saving per expiry | SAR 12.25 |
| Total expected saving | SAR 31,025 |
| Expected cost after calls | SAR 421,975 |
| No-action expected cost | SAR 453,000 |

Confusion matrix (predictions represent contact decisions):

| Actual outcome | Not contacted | Contacted |
|---|---:|---:|
| Renewed | 1,564 | 214 |
| Lapsed | 464 | 291 |

The savings are modeled estimates under the stated intervention assumptions, not measured causal impacts or realized revenue.

## 10. Responsible use, limitations and reproducibility

False negatives may miss retention opportunities; false positives may inconvenience members and consume staff capacity. Risk scores should support contact decisions only, not deny renewals or change prices. Unnecessary personal attributes and direct identifiers are not used as features. Monitor performance by plan, especially the monthly group, and reassess temporal drift. The data are synthetic; feature availability at the prediction moment and intervention effectiveness must be verified before deployment.

### Repository files

- `Copy_of_Wadi_Capstone_Demo_Student_TODO_2 (2).ipynb` — final notebook.
- `gym_renewals.csv` — synthetic dataset.
- `requirements.txt` — pinned core dependencies.
- `requirements-lock.txt` — 63 pinned packages from the clean environment.
- `reproduce.py` — runs each notebook code cell in sequence without a Jupyter kernel.
- `README.md` — project documentation.
- `results/` — generated CSV, JSON and PNG evidence, including `run_log.json` (seed, environment, dataset hash and final metrics).

### Re-run instructions

Clone this public repository, change into its directory, and create a fresh Python 3.13 environment on Linux. Install the locked dependencies, then run the notebook's code cells using the included runner:

```bash
git clone https://github.com/barakat9990/wadi-fitness-churn-prediction.git
cd wadi-fitness-churn-prediction
python -m pip install -r requirements-lock.txt
python reproduce.py "Copy_of_Wadi_Capstone_Demo_Student_TODO_2 (2).ipynb"
```

The script executes every code cell in order, stops if any raises an error, and saves the generated artifacts under `results/`. The notebook also runs in Google Colab. Seed: **42**.

### Reproduction verification

A fresh GitHub clone was executed in an isolated Python 3.13 environment on December 30, 2026 (Saudi Arabia time), using the pinned dependencies and the direct IPython runner. Every notebook code cell completed successfully, and the regenerated final metrics matched the original `results/final.json` exactly:

- ROC AUC: 0.755881673731181
- Average precision: 0.5487600666595062
- Expected saving: SAR 31,025
- Results match: True

Jupyter kernel startup in the isolated Colab runtime failed, so the direct runner was used instead. The experiment was verified on Linux in Colab; other operating systems and interpreter versions have not been verified. The pandas groupby deprecation warning did not prevent execution or change results.

## Acknowledgements

Dataset and capstone requirements: SDAIA Academy AE-201 Machine Learning Foundations and Model Evaluation student guide. Reported metrics are taken from the notebook outputs and corroborated by the successful clean-clone rerun described above.
