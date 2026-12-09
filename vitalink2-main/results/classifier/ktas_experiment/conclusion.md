# KTAS classifier comparison

This is an experimental comparison, not clinical validation.

## Data handling

- Target: `KTAS_expert` only; `Diagnosis in ED, Disposition, Length of stay_min, KTAS duration_min, mistriage, Error_group, KTAS_RN` and free-text `Chief_complain` are excluded.
- Features: Sex, Arrival mode, Injury, Mental, Pain, Age, NRS_pain, SBP, DBP, HR, RR, BT, Saturation.
- Real-only 5-fold stratified cross-validation; each validation fold contains held-out real KTAS rows.
- Numeric missing values are median-imputed and categorical values are most-frequent-imputed inside each fold's preprocessing pipeline.

## Results (5-fold stratified CV)

target         model training_data  real_rows  accuracy_mean  accuracy_std  macro_f1_mean  macro_f1_std  quadratic_weighted_kappa_mean  quadratic_weighted_kappa_std  recall_KTAS 1_mean  recall_KTAS 1_std  recall_KTAS 2_mean  recall_KTAS 2_std  recall_KTAS 3_mean  recall_KTAS 3_std  recall_KTAS 4_mean  recall_KTAS 4_std  recall_KTAS 5_mean  recall_KTAS 5_std  accuracy_within_one_level_mean  accuracy_within_one_level_std  recall_Critical_mean  recall_Critical_std  recall_Urgent_mean  recall_Urgent_std  recall_Stable_mean  recall_Stable_std
5class         Dummy     real_only       1267       0.384373      0.002182       0.111060      0.000455                       0.000000                      0.000000                0.00           0.000000            0.000000           0.000000            1.000000           0.000000            0.000000           0.000000            0.000000           0.000000                        0.920286                       0.001662                   NaN                  NaN                 NaN                NaN                 NaN                NaN
5class Random Forest     real_only       1267       0.561147      0.028644       0.523955      0.026459                       0.496629                      0.043256                0.70           0.200000            0.468182           0.052322            0.603787           0.054880            0.597014           0.056446            0.293333           0.076012                        0.884784                       0.017609                   NaN                  NaN                 NaN                NaN                 NaN                NaN
5class      LightGBM     real_only       1267       0.561928      0.022145       0.455261      0.056372                       0.465035                      0.054455                0.46           0.167332            0.400000           0.076399            0.640690           0.038798            0.642690           0.048928            0.066667           0.081650                        0.906069                       0.011045                   NaN                  NaN                 NaN                NaN                 NaN                NaN
5class       XGBoost     real_only       1267       0.592727      0.022130       0.477696      0.050946                       0.462637                      0.043883                0.50           0.223607            0.359091           0.043717            0.743425           0.022632            0.640635           0.061727            0.040000           0.059628                        0.909247                       0.011018                   NaN                  NaN                 NaN                NaN                 NaN                NaN
3class         Dummy     real_only       1267       0.421468      0.001625       0.197668      0.000536                       0.000000                      0.000000                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.000000             0.000000            0.000000           0.000000            1.000000           0.000000
3class Random Forest     real_only       1267       0.636955      0.017185       0.616989      0.015400                       0.497813                      0.037247                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.540571             0.045500            0.646770           0.032796            0.672351           0.041725
3class      LightGBM     real_only       1267       0.598263      0.008054       0.582930      0.016379                       0.464690                      0.039138                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.504245             0.066620            0.568609           0.053664            0.668506           0.043439
3class       XGBoost     real_only       1267       0.636168      0.017451       0.606272      0.029355                       0.479896                      0.049474                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                 NaN                NaN                             NaN                            NaN              0.410286             0.106698            0.695918           0.067020            0.685417           0.026560

The table reports fold mean and standard deviation. Per-class recall, accuracy, macro-F1, quadratic weighted kappa, and five-class accuracy within one level are included.

## Learning-curve interpretation

Curves use the real KTAS dataset for both training and validation; each training size is a subset of the real training fold.

### 5class
- **Dummy:** train macro-F1=0.111, validation macro-F1=0.111 (first-size validation=0.111); validation macro-F1 is comparatively flat near the largest training size; feature/model improvements may matter more than adding data alone.
- **Random Forest:** train macro-F1=0.873, validation macro-F1=0.529 (first-size validation=0.322); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **LightGBM:** train macro-F1=1.000, validation macro-F1=0.457 (first-size validation=0.305); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **XGBoost:** train macro-F1=0.865, validation macro-F1=0.485 (first-size validation=0.318); large train/validation gap: overfitting is plausible; regularization or more real data may help.

### 3class
- **Dummy:** train macro-F1=0.198, validation macro-F1=0.198 (first-size validation=0.198); validation macro-F1 is comparatively flat near the largest training size; feature/model improvements may matter more than adding data alone.
- **Random Forest:** train macro-F1=0.930, validation macro-F1=0.620 (first-size validation=0.506); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **LightGBM:** train macro-F1=1.000, validation macro-F1=0.583 (first-size validation=0.463); large train/validation gap: overfitting is plausible; regularization or more real data may help.
- **XGBoost:** train macro-F1=0.855, validation macro-F1=0.602 (first-size validation=0.486); large train/validation gap: overfitting is plausible; regularization or more real data may help.

## Use in the allocator

These metrics alone are not sufficient to select a clinically usable allocator model. The real dataset is small and KTAS 1 has limited support. Any allocator integration should remain an explicitly experimental simulation setting until independently validated by qualified clinical reviewers on representative real data.
