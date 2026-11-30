# Cross-encoder statement validation

Frozen wav2vec 2.0 Base on the existing RAVDESS roles.
One shared C opening; all bounds condition on the fitted diagnostics. State 5 is primary.

| State | Representation | Probe | F1 | Accuracy | F1 U95 | Acc. U95 |
|---:|---|---|---:|---:|---:|---:|
| 5 | original | linear | 0.9944 | 0.9944 | 1.0000 | 1.0000 |
| 5 | original | rbf_svm | 0.9861 | 0.9861 | 1.0000 | 1.0000 |
| 5 | leace | linear | 0.6302 | 0.6306 | 0.6768 | 0.6774 |
| 5 | leace | rbf_svm | 0.7776 | 0.7778 | 0.8170 | 0.8172 |
| 5 | pca64 | linear | 0.9944 | 0.9944 | 1.0000 | 1.0000 |
| 5 | pca64 | rbf_svm | 0.9806 | 0.9806 | 0.9973 | 0.9973 |
| 5 | pca64_leace | linear | 0.5665 | 0.5667 | 0.6067 | 0.6076 |
| 5 | pca64_leace | rbf_svm | 0.6694 | 0.6694 | 0.7183 | 0.7188 |
| 8 | original | linear | 0.9944 | 0.9944 | 1.0000 | 1.0000 |
| 8 | original | rbf_svm | 0.9944 | 0.9944 | 1.0000 | 1.0000 |
| 8 | leace | linear | 0.6186 | 0.6194 | 0.6672 | 0.6685 |
| 8 | leace | rbf_svm | 0.7715 | 0.7722 | 0.8164 | 0.8167 |
| 8 | pca64 | linear | 0.9972 | 0.9972 | 1.0000 | 1.0000 |
| 8 | pca64 | rbf_svm | 0.9889 | 0.9889 | 0.9973 | 0.9973 |
| 8 | pca64_leace | linear | 0.5667 | 0.5667 | 0.6120 | 0.6124 |
| 8 | pca64_leace | rbf_svm | 0.6750 | 0.6750 | 0.7069 | 0.7074 |

State 5, leace: **FAIL_RESIDUAL_DECODABILITY**.

State 5, pca64_leace: **FAIL_RESIDUAL_DECODABILITY**.
Primary adjusted lower F1: {'linear': 0.5142006246822111, 'rbf_svm': 0.608328497555224}; clear residual recovery: True.

State 8, leace: **FAIL_RESIDUAL_DECODABILITY**.

State 8, pca64_leace: **FAIL_RESIDUAL_DECODABILITY**.

All preservation checks, precision flags and paired differences are in the CSV/JSON artifacts.
No new WavLM fit, reliance test, OOD retraining or independent corpus evaluation was performed.
