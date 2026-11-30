"""Inputs shared by the prospectively frozen wav2vec replication stages."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..data.manifest import read_parquet_manifest
from ..data.ravdess import validate_ravdess_manifest
from .m3 import sha256_file
from .probes import ProbeConfig, inner_splits
from .validity_splits import cell_id, frozen_probe_cv, role_indices

PROTOCOL_COMMIT = "659028b9a87384f6cdae1b2817e1e4b789fe2a64"
CONFIG = Path("configs/experiments/w2v2_validity.json")
PROTOCOL = Path("W2V2_VALIDITY_PROTOCOL.md")
A_CV = Path("configs/experiments/w2v2_validity_a_cv.parquet")
MANIFEST = Path("artifacts/manifests/ravdess.parquet")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"immutable file hash mismatch: {path.name}")


def protocol() -> dict:
    for path in (CONFIG, PROTOCOL):
        blob = subprocess.check_output(["git", "show", f"{PROTOCOL_COMMIT}:research2027/{path.as_posix()}"])
        if blob.decode("utf-8").replace("\r\n", "\n") != path.read_text(encoding="utf-8"):
            raise ValueError(f"pre-fitting protocol mismatch: {path}")
    return read_json(CONFIG)


def historical_inputs(config: dict) -> int:
    count = 0
    for name, digest in config["old_result_manifests"].items():
        root = Path("results") / name
        path = root / "output_sha256.json"
        check_file(path, digest)
        for filename, expected in read_json(path).items():
            check_file(root / filename, expected)
            count += 1
    m3 = Path("results/m3-wavlm-ravdess-20260930/provenance.json")
    for name, expected in read_json(m3)["input_sha256"].items():
        check_file(Path(name), expected)
    return count


def metadata(config: dict):
    reference = Path("results") / config["reference_run"]
    check_file(reference / "output_sha256.json", config["old_result_manifests"][reference.name])
    check_file(reference / "config.json", read_json(reference / "output_sha256.json")["config.json"])
    recipe = read_json(reference / "config.json")
    roles_path, b_path = Path(recipe["roles_file"]), Path(recipe["cv_file"])
    for path, key in ((MANIFEST, "manifest_sha256"), (roles_path, "roles_sha256"), (b_path, "b_cv_sha256"),
                      (A_CV, "a_cv_sha256"), (reference / "bootstrap_clusters.npz", "bootstrap_clusters_sha256")):
        check_file(path, config[key])
    rows = sorted(read_parquet_manifest(MANIFEST), key=lambda r: r.utterance_id)
    validate_ravdess_manifest(rows)
    roles = pq.read_table(roles_path).to_pylist()
    b_records = pq.read_table(b_path).to_pylist()
    indices = role_indices(rows, roles)
    b_cv = frozen_probe_cv(rows, roles, b_records, 3)
    a = [rows[i] for i in indices["A"]]
    a_cv = inner_splits(np.array([r.emotion for r in a]), ProbeConfig(), np.array([cell_id(r) for r in a]))
    expected = sorted(({"utterance_id": a[i].utterance_id, "cell_id": cell_id(a[i]), "validation_fold": k}
                       for k, (_, valid) in enumerate(a_cv) for i in valid), key=lambda r: r["utterance_id"])
    if pq.read_table(A_CV).to_pylist() != expected:
        raise ValueError("A-only selection folds differ from the committed IDs")
    return rows, recipe, {"indices": indices, "cv": b_cv, "a_cv": a_cv}
