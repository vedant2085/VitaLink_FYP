# KTAS vitals-only 3-class baselines

Five-fold stratified cross-validation with seed 42. Each row uses the same held-out split.
XGBoost uses the unchanged ambulance-available feature set; NEWS2 uses only six monitor vital signs with fold-local median imputation; the majority baseline predicts the training-fold majority class.

target                 model  real_rows                             input_features  critical_correct_oof  critical_total_oof  critical_recall_oof  accuracy_mean  accuracy_std  macro_f1_mean  macro_f1_std  recall_Critical_mean  recall_Critical_std
3class XGBoost (vitals-only)       1267 Sex, Age, SBP, DBP, HR, RR, BT, Saturation                    83                 246             0.337398       0.493312      0.021436       0.467590      0.026280              0.337388             0.058636
3class        Majority class       1267                 none (most-frequent class)                     0                 246             0.000000       0.421468      0.001625       0.197668      0.000536              0.000000             0.000000
3class    NEWS2 (six vitals)       1267           HR, Saturation, SBP, DBP, RR, BT                    25                 246             0.101626       0.475908      0.018416       0.352603      0.031333              0.101469             0.031378

Critical recall includes the pooled out-of-fold count (`critical_correct_oof / critical_total_oof`); KTAS 1–2 form the CRITICAL class, with 246 critical cases in this dataset.

The approximately 62% figure reported elsewhere is a five-class model using the full 13-feature triage set: Sex, Age, Arrival mode, Injury, Mental, Pain, SBP, DBP, HR, RR, BT, Saturation, and NRS_pain. It is not directly comparable to the three-class ambulance-available result here, which uses Sex, Age, and the six monitor vitals.

The simulation classifier remains synthetic-trained. KTAS vitals feed the simulation; the KTAS classifier is evaluated separately.
