# KTAS classifier comparison

This is an experimental comparison, not clinical validation.

## Data handling

- Target: `KTAS_expert` only; `Diagnosis in ED, Disposition, Length of stay_min, KTAS duration_min, mistriage, Error_group, KTAS_RN` and free-text `Chief_complain` are excluded.
- Feature set `ambulance_available`: Sex, Age, SBP, DBP, HR, RR, BT, Saturation.
- The `ambulance_available` evaluation excludes arrival mode, injury, mental status, pain/NRS, chief complaint, nurse KTAS_RN, and all post-triage fields.
- Severity mapping for simulation: KTAS 1–2 CRITICAL, 3 MODERATE, 4–5 STABLE (ASSUMPTION, VERIFY).
- Real-only 5-fold stratified cross-validation; each validation fold contains held-out real KTAS rows.
- Numeric missing values are median-imputed and categorical values are most-frequent-imputed inside each fold's preprocessing pipeline.

## Results (5-fold stratified CV)

target         model training_data  real_rows  accuracy_mean  accuracy_std  macro_f1_mean  macro_f1_std  quadratic_weighted_kappa_mean  quadratic_weighted_kappa_std  recall_KTAS 1_mean  recall_KTAS 1_std  recall_KTAS 2_mean  recall_KTAS 2_std  recall_KTAS 3_mean  recall_KTAS 3_std  recall_KTAS 4_mean  recall_KTAS 4_std  recall_KTAS 5_mean  recall_KTAS 5_std  accuracy_within_one_level_mean  accuracy_within_one_level_std  recall_Critical_mean  recall_Critical_std  recall_Moderate_mean  recall_Moderate_std  recall_Stable_mean  recall_Stable_std
5class         Dummy     real_only       1267       0.384373      0.002182       0.111060      0.000455                       0.000000                      0.000000            0.000000           0.000000            0.000000           0.000000            1.000000           0.000000            0.000000           0.000000            0.000000           0.000000                        0.920286                       0.001662                   NaN                  NaN                   NaN                  NaN                 NaN                NaN
5class Random Forest     real_only       1267       0.376465      0.040180       0.325704      0.045044                       0.305796                      0.049572            0.493333           0.277288            0.431818           0.077072            0.303808           0.039870            0.459723           0.055884            0.133333           0.047140                        0.832666                       0.031496                   NaN                  NaN                   NaN                  NaN                 NaN                NaN
5class      LightGBM     real_only       1267       0.397003      0.064105       0.294042      0.067676                       0.269283                      0.096826            0.153333           0.086923            0.331818           0.076399            0.406291           0.070654            0.487984           0.096806            0.053333           0.086923                        0.877626                       0.033546                   NaN                  NaN                   NaN                  NaN                 NaN                NaN
5class       XGBoost     real_only       1267       0.423021      0.047390       0.334063      0.075205                       0.322092                      0.085851            0.413333           0.295898            0.300000           0.077739            0.424869           0.041490            0.546894           0.068556            0.013333           0.029814                        0.898954                       0.017926                   NaN                  NaN                   NaN                  NaN                 NaN                NaN
3class         Dummy     real_only       1267       0.421468      0.001625       0.197668      0.000536                       0.000000                      0.000000                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.000000             0.000000              0.000000             0.000000            1.000000           0.000000
3class Random Forest     real_only       1267       0.457010      0.024493       0.445253      0.027663                       0.304870                      0.036560                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.443102             0.044219              0.355418             0.072518            0.556304           0.067673
3class      LightGBM     real_only       1267       0.447518      0.012831       0.439502      0.018456                       0.290383                      0.036187                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.406449             0.039915              0.375805             0.048956            0.531846           0.053125
3class       XGBoost     real_only       1267       0.493312      0.021436       0.467590      0.026280                       0.329149                      0.054204                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.337388             0.058636              0.381822             0.044458            0.666761           0.049031

The table reports fold mean and standard deviation. Per-class recall, accuracy, macro-F1, quadratic weighted kappa, and five-class accuracy within one level are included.

## Learning-curve interpretation

Curves use the real KTAS dataset for both training and validation; each training size is a subset of the real training fold.

### 5class
- **Dummy:** train macro-F1=0.111, validation macro-F1=0.111 (first-size validation=0.111); validation macro-F1 is comparatively flat near the largest training size; feature/model improvements may matter more than adding data alone.
- **Random Forest:** train macro-F1=0.906, validation macro-F1=0.331 (first-size validation=0.251); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **LightGBM:** train macro-F1=1.000, validation macro-F1=0.288 (first-size validation=0.271); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **XGBoost:** train macro-F1=0.777, validation macro-F1=0.335 (first-size validation=0.262); large train/validation gap: overfitting is plausible; regularization or more real data may help.

### 3class
- **Dummy:** train macro-F1=0.198, validation macro-F1=0.198 (first-size validation=0.198); validation macro-F1 is comparatively flat near the largest training size; feature/model improvements may matter more than adding data alone.
- **Random Forest:** train macro-F1=0.975, validation macro-F1=0.449 (first-size validation=0.440); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **LightGBM:** train macro-F1=0.998, validation macro-F1=0.444 (first-size validation=0.412); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **XGBoost:** train macro-F1=0.790, validation macro-F1=0.466 (first-size validation=0.426); large train/validation gap: overfitting is plausible; regularization or more real data may help.

## Use in the allocator

These metrics alone are not sufficient to select a clinically usable allocator model. The real dataset is small and KTAS 1 has limited support. Any allocator integration should remain an explicitly experimental simulation setting until independently validated by qualified clinical reviewers on representative real data.

## Baseline and comparison caveat

See [baseline_comparison.md](./baseline_comparison.md) for the majority-class and NEWS2 results on the same three-class folds, including pooled CRITICAL recall counts. The approximately 62% figure reported elsewhere is from a five-class model using the full 13-feature triage set (Sex, Age, Arrival mode, Injury, Mental, Pain, SBP, DBP, HR, RR, BT, Saturation, and NRS_pain); it is not directly comparable to the three-class ambulance-available evaluation (Sex, Age, and six monitor vitals).
