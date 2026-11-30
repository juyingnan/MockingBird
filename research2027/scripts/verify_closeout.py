"""Verify the closed studies. No extraction, fitting, model prediction or new bootstrap draws."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from mockingbird2027.analysis.cross_protocol import check_file, historical_inputs, metadata, protocol, read_json
from mockingbird2027.analysis.cross_reporting import statement_draws, verify_and_report
from mockingbird2027.analysis.das_experiment import load_inputs as das_inputs, verify_study
from mockingbird2027.analysis.m3 import load_m3_inputs, sha256_file, verify_result_tables
from mockingbird2027.analysis.m4_reporting import verify_m4
from mockingbird2027.analysis.validity_reporting import verify_validity
from mockingbird2027.models.w2v2 import INPUTS, archive_audio


RUNS = {
    "m3-wavlm-ravdess-20260930": "8160bc8733cdbf2f03792ddee8cc4a6b1089dcff",
    "m4-wavlm-ravdess-20260930": "9d4ca4b0d95d2bad56199d0e54942d820e7f7a95",
    "m4-validity-v1-wavlm-ravdess-20260930": "24607d4bf5bb739546b945156f36a26b5c0d1c03",
    "das-statement-wavlm-ravdess-20261008": "62b3e97a4f6178671235c7261c4df6262cb5eb42",
    "w2v2-statement-validity-ravdess-20261130": "00d918d78066a24fd1b99d63b5d4592cddd4299d",
}
BASE = Path("results")
OUT = BASE / "verification-closeout-20261130"
REFERENCE_TEST = Path("tests/test_w2v2_extract.py")
REFERENCE_CASE = "test_leace_matches_independent_binary_constrained_solution"


def git(*args):
    return subprocess.check_output(["git", *args])


def verify_tree(root, commit):
    entries = git("ls-tree", "--full-tree", "-r", "-z", f"{commit}:research2027/{root.as_posix()}").split(b"\0")
    blobs = {}
    for entry in filter(None, entries):
        desc, name = entry.split(b"\t", 1)
        blobs[name.decode()] = desc.split()[2].decode()
    files = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if files != set(blobs):
        raise ValueError(f"{root.name}: incomplete or unexpected files relative to result commit")
    for name, blob in blobs.items():
        data = (root / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
            raise ValueError(f"{root.name}/{name}: differs from historical Git blob")
    manifest = read_json(root / "output_sha256.json")
    for name, h in manifest.items():
        check_file(root / name, h)
    return {"result_commit": commit, "git_blobs": len(blobs), "sha256_payloads": len(manifest),
            "manifest_sha256": sha256_file(root / "output_sha256.json")}


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def symmetric_bounds(cfg, rows, indices):
    ref = BASE / cfg["reference_run"]
    cross = BASE / cfg["run"]
    truth = {rows[i].utterance_id: (rows[i].speaker_id, str(rows[i].statement_id)) for i in indices["C"]}
    with np.load(ref / "bootstrap_clusters.npz", allow_pickle=False) as archive:
        clusters, counts = archive["speakers"], archive["counts"]
    results = []
    for encoder, path in (("WavLM", ref), ("wav2vec", cross / "layer_05")):
        regenerated, _ = statement_draws(path, truth, clusters, counts)
        with np.load(path / "bootstrap_clusters.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["speakers"], clusters)
            np.testing.assert_array_equal(a["counts"], counts)
        target = "pca64_leace"
        for probe in ("linear", "rbf_svm"):
            key = f"{target}__{probe}__statement"
            saved = pq.read_table(path / "bootstrap_scores.parquet", filters=[("model_id", "=", key)]).sort_by("draw")
            np.testing.assert_array_equal(saved["draw"].to_numpy(), np.arange(10000))
            f1 = saved["macro_f1"].to_numpy()
            np.testing.assert_allclose(f1, regenerated[key][0], atol=1e-12, rtol=0)
            bound = float(np.quantile(f1, cfg["statement_lower_quantile"], method="linear"))
            if encoder == "wav2vec":
                stored = read_json(cross / "decision.json")["5"][target]["primary_lower_f1"][probe]
                if bound != stored:
                    raise ValueError("prospectively specified lower bound differs from published result")
            results.append({"encoder": encoder, "layer": 5, "arm": target, "probe": probe, "metric": "macro_f1",
                            "quantile": cfg["statement_lower_quantile"], "draws": len(f1), "lower": bound,
                            "above_0.55": bound > .55, "status": "retrospective" if encoder == "WavLM" else "prespecified",
                            "score_file_sha256": sha256_file(path / "bootstrap_scores.parquet")})
    return csv_bytes(results)


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="create a new, non-overwriting verification bundle")
    group.add_argument("--artifacts-only", action="store_true", help="portable Git/payload and symmetric-bound checks only")
    args = parser.parse_args()
    cfg = protocol()
    rows, _, source = metadata(cfg)
    trees = {run: verify_tree(BASE / run, commit) for run, commit in RUNS.items()}
    bounds = symmetric_bounds(cfg, rows, source["indices"])
    if not args.write:
        for name, h in read_json(OUT / "output_sha256.json").items():
            check_file(OUT / name, h)
        if bounds != (OUT / "primary_lower_bounds.csv").read_bytes() or trees != read_json(OUT / "verification.json")["frozen_trees"]:
            raise ValueError("saved cross-encoder bounds or verified tree inventory differ")
    if args.artifacts_only:
        print("Portable frozen-tree, payload, draw-by-draw and symmetric-bound checks passed (no private inputs).")
        return
    old_m3, old_m4, old_v1, das, new = (BASE / name for name in RUNS)
    inputs = load_m3_inputs(read_json(old_m3 / "provenance.json")["config"])
    historical_inputs(cfg)
    with threadpool_limits(limits=1):
        checks = [verify_result_tables(old_m3, inputs), verify_m4(old_m4, inputs), verify_validity(old_v1, inputs),
                  verify_study(das, das_inputs(Path("configs/experiments/das_statement.json")))]
        for directory, check in zip((old_m3, old_m4, old_v1, das), checks, strict=True):
            recorded = read_json(directory / "verification.json")
            if directory == old_m4:
                # This field includes floating-point operator diagnostics, not only discrete predictions.
                a, b = check.pop("maximum_recomputation_error"), recorded.pop("maximum_recomputation_error")
                if not (0 <= a <= 1e-9 and 0 <= b <= 1e-9):
                    raise ValueError("M4 recomputation exceeded its original numerical tolerance")
                print(f"M4 maximum numerical error: recorded {b:.6g}, reproduced {a:.6g}; tolerance 1e-9")
            if check != recorded:
                raise ValueError(f"saved numeric verification differs for {directory.name}")
        if not (new / "output_sha256.json").is_file():
            raise ValueError("refusing verification without a completed replication")
        verify_and_report(cfg)
    subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REFERENCE_TEST}::{REFERENCE_CASE}"], check=True)
    audio = archive_audio(cfg, rows)
    archive = INPUTS / "release" / cfg["archive"]
    with zipfile.ZipFile(archive) as z:
        members = [Path(p).name for p in z.namelist() if p.lower().endswith(".wav") and "__MACOSX" not in p]
    if len(set(members)) != len(members) or len(members) != len(rows):
        raise ValueError("zip has duplicate or missing speech members")
    with archive.open("rb") as f:
        md5 = hashlib.file_digest(f, "md5").hexdigest()
    if md5 != "bc696df654c87fed845eb13823edef8a":
        raise ValueError("official Zenodo speech archive MD5 differs")
    hashes = csv_bytes([{"utterance_id": row.utterance_id, "wav_sha256": sha256_file(path)}
                        for row, path in zip(rows, audio, strict=True)])
    for filename, h in cfg["checkpoint_sha256"].items():
        check_file(INPUTS / "checkpoint" / filename, h)
    record = {"scope": "verification_only_no_new_scientific_fits_or_test_predictions",
              "frozen_trees": trees, "numerical_verifiers_pass": list(RUNS), "M4_operator_recheck_tolerance": 1e-9,
              "symmetric_bounds": {"arm": "layer 5 PCA64 + LEACE", "quantile": .025, "method": "linear",
                                   "clusters": 24, "shared_draws": 10000, "within_encoder_probes": 2,
                                   "WavLM": "post_hoc_descriptive", "wav2vec": "prespecified",
                                   "unchanged_decisions": True, "persisted_scores_checked_against_predictions": True},
              "reference": {"implementation": "independent binary constrained SVD/pseudoinverse solution, not third-party LEACE",
                            "test": f"{REFERENCE_TEST.as_posix()}::{REFERENCE_CASE}", "test_sha256": sha256_file(REFERENCE_TEST),
                            "seed": 42, "synthetic_design": [64, 5], "evaluation_vectors": 13,
                            "ranks": [5, 4], "atol": 1e-9, "rtol": 1e-9, "both_reference_tests_pass": True},
              "audio": {"release": cfg["audio_release"], "archive": cfg["archive"], "license": "CC BY-NC-SA 4.0",
                        "zenodo_md5": md5, "archive_sha256": cfg["audio_archive_sha256"], "matched_files": len(audio),
                        "manifest_sha256": cfg["manifest_sha256"], "current_files_match_archive_and_historical_metadata": True,
                        "per_wav_sha256_csv": hashlib.sha256(hashes).hexdigest(),
                        "historical_waveform_hashes_recorded": False, "historical_waveform_byte_identity": "not independently provable",
                        "historical_cache_fingerprint": inputs.metadata["fingerprint"]}}
    data = {"primary_lower_bounds.csv": bounds, "audio_sha256.csv": hashes, "verification.json": json_bytes(record)}
    if args.write:
        head = git("rev-parse", "HEAD").decode().strip()
        if git("status", "--porcelain", "--", "scripts/verify_closeout.py"):
            raise ValueError("commit the verification program before producing the closure bundle")
        data["provenance.json"] = json_bytes({"experiment_id": OUT.name, "git_commit": head, "no_new_experiment": True,
                                             "verifier_sha256": sha256_file(Path(__file__)), "sources": RUNS})
        OUT.mkdir(exist_ok=False)
        for file, payload in data.items():
            (OUT / file).write_bytes(payload)
        (OUT / "output_sha256.json").write_bytes(json_bytes({k: hashlib.sha256(v).hexdigest() for k,v in data.items()}))
    else:
        check_file(Path(__file__), read_json(OUT / "provenance.json")["verifier_sha256"])
        if any((OUT / k).read_bytes() != v for k, v in data.items()):
            raise ValueError("full closure verification does not reproduce")
    print(bounds.decode(), "All five bundles, numerical verifiers, reference fixtures and available audio verified.", sep="\n")


if __name__ == "__main__":
    main()
