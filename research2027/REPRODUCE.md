# Verify the closed research record

Five scientific bundles are frozen. The sixth directory,
`verification-closeout-20261130`, contains derived verification only.
Do **not** run `extract`, `fit`, `evaluate`, or historical stage scripts
to check the submission. In particular do not remove a C-open marker.

From `research2027`, with complete Git history and the historical tracked
files present (not an archive of only the latest source):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-w2v2.txt -e .
.\.venv\Scripts\python.exe -m pip check
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe scripts\verify_closeout.py --artifacts-only
.\.venv\Scripts\python.exe -m pytest -q
```

The portable audit needs no downloaded audio/weights, encoder inference or
private fitted probes. It checks all five original result directories against
their exact Git trees (375 blobs), all 369 SHA-256 payload entries, the
closeout outputs, frozen IDs and folds. It recomputes the layer-5 PCA-64 +
LEACE statement F1 lower bounds directly from each probe's 10,000 saved
scores and compares those scores draw by draw to the independent binary
confusion-count calculation from the saved utterance predictions and common
actor multiplicities. Pixel plots, metadata, negative/blocked rows and files
outside individual output manifests are covered by the Git-tree check.

For the full original-environment audit retain the Windows checkout with
its source line-ending conventions, the already-produced wav2vec pooled
cache and metadata under `artifacts\embeddings\ravdess\facebook_wav2vec2-base`,
and the private release/checkpoint inputs in the paths specified in [RUNS.md](RUNS.md).
Then run `.\.venv\Scripts\python.exe scripts\verify_closeout.py` (no flags).
It also verifies the historic WavLM cache/IDs and model configuration;
recomputes the discovery, intervention, four-arm and DAS reports using their
original verification routines; and verifies every wav2vec probe score,
bound, decision and paired comparison from disk. It does not need the
private serialized B models or run a prediction pass. Missing private inputs
are an explicit limitation of a fresh clone; do not silently substitute
the portable audit for the full check. `--write` was used only to create
the verification packet and refuses to overwrite it.

## What was confirmed

- **Precision.** At the common layer, the individual one-sided F1 lower
  bounds use the 2.5th percentile (linear interpolation; Bonferroni for
  two probes *within* an encoder). WavLM linear/nonlinear: 0.5266/0.6139;
  wav2vec: 0.5142/0.6083. Only nonlinear lower bounds exceed 0.55.
  The wav2vec rule preceded C; the WavLM calculation was requested after
  its results were known. It is descriptive, not a revised decision or
  joint four-test confirmation. No intervals were obtained by refitting.
- **Independent LEACE reference.** Both parametrizations of
  `tests/test_w2v2_extract.py::test_leace_matches_independent_binary_constrained_solution`
  passed again. The fixture derives the minimum-distortion binary correction
  independently using the pseudoinverse of the centered design matrix;
  the production implementation uses covariance eigendecomposition and
  whitening. With a fixed seed, 64-by-5 full-rank and rank-deficient
  designs are fitted, and their transformed held-out synthetic vectors
  agree elementwise within `atol=rtol=1e-9`. This is a separate
  mathematical implementation check, **not** a comparison with an
  installed third-party LEACE package, a proof for every numerical
  geometry, or a new scientific run. The historical M4 joint operator
  verification reproduced its original tolerance (`1e-9`; maximum
  discrepancy of order `1e-15`), not necessarily the same last bit of
  a floating-point matrix product.
- **Recording identity.** The current wav2vec inputs were checked against
  [Livingstone and Russo's official release](https://zenodo.org/records/1188976)
  (CC BY-NC-SA 4.0; speech ZIP MD5 `bc696df654c87fed845eb13823edef8a`).
  Its SHA-256 is `5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657`.
  The 1,440 unique members match the extracted WAV bytes, historical
  manifest IDs, labels, rates and durations. [Per-file SHA-256s](results/verification-closeout-20261130/audio_sha256.csv)
  identify this verified release without exposing paths or waveforms.
  Historical WavLM verification binds the metadata-manifest hash, sorted
  IDs, frontend/model revision and immutable pooled cache. It did **not**
  record a historical audio-archive or per-WAV digest. Its original
  WAV paths were not available at closeout. Matching metadata, durations,
  cached IDs and current audio is not retrospective proof of byte-identical
  historical waveforms. The paired analyses do establish identical evaluation
  IDs, labels, splits and actor draws.

The execution entries and their immutable scientific commits are in
[RUNS.md](RUNS.md). Verification does not promote descriptive transfer
gaps or failed removal into evidence of reliance or harmful use.
