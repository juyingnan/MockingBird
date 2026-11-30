# Cross-encoder statement-removal validation: execution freeze

Approved 2026-11-30 against paper proposal `7f0cab0091d50438cc486b32258661160dfad293`.
This is a new bounded study, not a change to any previous result. Run ID:
`w2v2-statement-validity-ravdess-20261130`. Run from `research2027`.

**Inputs.** Use Livingstone & Russo's RAVDESS audio-only speech release
(Zenodo 1188976, CC BY-NC-SA 4.0); verify the archive, all WAV identities,
rates and lengths against the historical manifest. Keep audio private.
Use audio-only pretrained `facebook/wav2vec2-base` at the revision and
SHA-256s in the configuration, never the CTC or an emotion checkpoint.
Verify every loaded backbone tensor; only pretraining-head tensors may be
unused. Complete utterances, mono/polyphase 16 kHz, native normalization,
eval/inference mode, batch 1, no padding, no forward attention mask or
augmentation, float32 mean of valid frames, float16 cache of states 0--12.
Only one bounded CPU job (2 Torch intra-op threads, 1 inter-op, 1 BLAS
thread for learned analyses). No GPU reservation or additional sweep.
The first 16 sorted A utterances constitute the extraction smoke; reuse
their features in the full cache after validating the smoke.

**Selection and fitting.** Bind the exact historical role/B-CV and new
A-CV files before fitting. State 5 is primary. For the only sensitivity,
train emotion logistic probes on original states 1--12, using only the
720 A recordings, the committed three complete-cell A folds and the old
training-only standardized C grid. Maximize mean macro-F1; exact ties
prefer lower state then smaller C. Save every candidate and selected state
before constructing any removal. Deduplicate state 5. At every selected
state use the unchanged V1 four arms, float64 scaler/PCA/erasers fitted
only on A, no whitening or extra pre-LEACE scaling after PCA. Fit every
diagnostic independently on B (360) using its persisted folds; no C-derived
choice. For each layer: five linear attributes and one statement RBF
probe per arm = 24 final models. The frozen V1 configuration supplies all
solver, dimensionality, numerical, bootstrap and preservation settings.
Record trained rank, A displacements, support/conditioning and residuals.
The full cross-layer inventory, transforms and fit hashes must be committed
and verified before opening C in one evaluation phase. No refit or new
prediction run after the persistent C-open marker.

**Decisions.** Primary = PCA64+LEACE at state 5. For both statement
probes, original and PCA64 must be competent (F1 >= .60); PCA64 minus
candidate F1 >= .10; both candidate F1 and accuracy and their individual
one-sided 95% upper bounds <= .55. All three original/PCA/candidate
preservation comparisons must pass: emotion F1 loss <= .10 and at most
one unrelated loss > .20 among speaker, gender and intensity. Evaluate
full LEACE secondarily by analogous original-to-LEACE rules. Report all
flags including compression-only, weak baselines, collateral and
precision failures. The same 10,000 resampled actor-count vectors and
actor order as V1 are mandatory. Use linear percentile interpolation;
no refitting. For the primary state's candidate only, a 2.5th-percentile
F1 lower bound > .55 for either probe, with competent baselines and
verified construction, counts as clear residual evidence (one-sided
Bonferroni for two probes). Point failure alone is not that evidence.
Secondary layer findings never replace the primary.

**Comparison.** Join by utterance, actor and label, not row position.
At state 5 compare wav2vec minus frozen WavLM F1 (original, full LEACE,
PCA-only and candidate); also compare the within-encoder PCA-only minus
candidate reduction. Report paired 2.5/97.5 percentiles for these
descriptive differences using the shared actor draws. No WavLM refit.
C (360) is independent of the new fitting but has been evaluated for
WavLM; this is neither a fresh corpus nor unseen-speaker generalization.

**Stop and preservation.** Store all predictions, metrics, bounds,
per-actor counts, CV scores, frozen model/transform hashes, acquisition
and code provenance, timings, input/output checksums, and numerical
verification. Recompute from stored predictions without reopening C. All
old result manifests and their contents must be identical before and after.
No new dimension, layer rescue, seed, model, MP, DAS, fixed-head reliance,
speaker erasure, OOD retraining or additional corpus, whatever the result.
An engineering failure is not a scientific outcome.
