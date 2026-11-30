"""Commit all wav2vec A/B fits before a single C evaluation across the declared layers."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ..data.manifest import write_json
from ..models.w2v2 import CACHE, validate_cache
from .cross_protocol import A_CV, CONFIG, PROTOCOL, PROTOCOL_COMMIT, check_file, historical_inputs, metadata, protocol, read_json
from .das_experiment import require_committed_freeze, utc_now
from .m3 import M3Inputs, git_provenance, sha256_file, write_csv
from .m4 import parameters_hash
from .probes import ProbeConfig, fit_probe
from .validity import ValidityRunner, probe_parameters
from .validity_splits import cell_id


class LockedLayer(ValidityRunner):
    def __init__(self, config, inputs, source, directory, *, phase):
        super().__init__(config, inputs, source, directory)
        self.phase = phase
        self.reads = []

    def role_features(self, role):
        sequence = {"fit": ["A", "B"], "evaluate": ["C"]}[self.phase]
        if self.reads + [role] != sequence[:len(self.reads) + 1] or role in self.reads:
            raise RuntimeError(f"forbidden {role} access in {self.phase}")
        if role == "C" and not (self.output_dir.parent / "C_opened.json").is_file():
            raise RuntimeError("C is locked until the committed global freeze is verified")
        self.reads.append(role)
        return super().role_features(role)


def selection(inputs, source, config):
    ai = source["indices"]["A"]
    y = np.array([inputs.rows[i].emotion for i in ai])
    groups = np.array([cell_id(inputs.rows[i]) for i in ai])
    candidates = []
    for layer in config["selection_states"]:
        matrix = np.load(inputs.cache / f"layer_{layer:02d}.npy", mmap_mode="r", allow_pickle=False)
        search = fit_probe(matrix[ai].astype(np.float64), y, ProbeConfig(), groups=groups)
        for actual, expected in zip(search.cv, source["a_cv"], strict=True):
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        for i, params in enumerate(search.cv_results_["params"]):
            candidates.append({"layer": layer, "c": float(params["classifier__C"]),
                               "mean_macro_f1": float(search.cv_results_["mean_test_score"][i]),
                               **{f"fold_{k}": float(search.cv_results_[f"split{k}_test_score"][i]) for k in range(3)}})
    best = min(candidates, key=lambda x: (-x["mean_macro_f1"], x["layer"], x["c"]))
    return candidates, best


def layer_inventory(layers, arms, attributes):
    return {(layer, arm, probe, attr) for layer in layers for arm in arms
            for probe, attr in ([("linear", a) for a in attributes] + [("rbf_svm", "statement")])}


def inventory_hashes(runners):
    inventory = {}
    for layer, r in runners.items():
        if parameters_hash(r.arms.parameters()) != r.preprocessing_hash:
            raise RuntimeError("A transform hash differs from fit")
        fits = {row["model_id"]: row["frozen_parameter_hash"] for row in r.model_rows}
        for (arm, probe, attr), model in r.models.items():
            name = f"{arm}__{probe}__{attr}"
            h = parameters_hash(probe_parameters(model, probe))
            if fits[name] != h:
                raise RuntimeError("B probe hash differs from fit")
            inventory[f"L{layer:02d}__{name}"] = h
    expected = layer_inventory(list(runners), r.config["arms"], r.config["attributes"])
    if set(inventory) != {f"L{layer:02d}__{arm}__{probe}__{attr}" for layer, arm, probe, attr in expected}:
        raise RuntimeError("incomplete cross-layer A/B freeze")
    return inventory


def science_tree():
    return subprocess.check_output(["git", "rev-parse", "HEAD:research2027/src"], text=True).strip()


def working_inputs(config):
    rows, recipe, source = metadata(config)
    meta = validate_cache(config, rows)
    study = {k: recipe[k] for k in ("seed", "arms", "attributes", "linear_probe", "rbf_probe", "numerics", "pca",
                                     "bootstrap", "validity", "primary_arm", "incremental_reference", "roles_sha256", "cv_sha256")}
    inputs = M3Inputs(rows, {}, CACHE, {"hidden_size": 768, "fingerprint": meta["fingerprint"]}, {})
    return study, source, inputs, meta


def study_root(config):
    return Path("results") / config["run"]


def private_state(config):
    return Path("artifacts/w2v2_fits") / config["run"] / "frozen.joblib"


def fit(config):
    start = time.monotonic()
    git = git_provenance()
    old_count = historical_inputs(config)
    study, source, inputs, cache = working_inputs(config)
    root = study_root(config)
    root.mkdir(exist_ok=False)
    private = private_state(config)
    private.parent.mkdir(parents=True, exist_ok=False)
    write_json({"phase": "fit", "status": "in_progress", "C_access_count": 0}, root / "status.json")
    shutil.copyfile(CONFIG, root / "config.json")
    shutil.copyfile(PROTOCOL, root / "protocol.md")
    shutil.copyfile(A_CV, root / "a_cv.parquet")
    shutil.copyfile(CACHE / "metadata.json", root / "extraction.json")
    provenance = {**git, "experiment_id": config["run"], "protocol_commit": PROTOCOL_COMMIT,
                  "source_tree": science_tree(), "reference_commit": config["reference_commit"],
                  "config_sha256": sha256_file(CONFIG), "cache_fingerprint": cache["fingerprint"],
                  "extraction_commit": cache["git_commit"], "historical_payloads_verified": old_count,
                  "packages": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "joblib", "torch", "transformers",
                                                       "pyarrow", "threadpoolctl")}, "started_utc": utc_now()}
    write_json(provenance, root / "provenance.json")
    candidates, best = selection(inputs, source, config)
    layers = list(dict.fromkeys([config["primary_state"], best["layer"]]))
    write_csv(candidates, root / "layer_selection.csv")
    write_json({"selected": best, "layers": layers, "role": "A", "fit_n": len(source["indices"]["A"]),
                "A_cv_sha256": config["a_cv_sha256"], "B_or_C_used": False, "timestamp_utc": utc_now()},
               root / "candidate_frozen.json")
    runners = {}
    local_state = {}
    for layer in layers:
        directory = root / f"layer_{layer:02d}"
        directory.mkdir()
        recipe = {**study, "layer": layer}
        write_json({"config": recipe}, directory / "provenance.json")
        ref = Path("results") / config["reference_run"]
        for name in ("roles.parquet", "probe_cv.parquet"):
            shutil.copyfile(ref / name, directory / name)
        r = LockedLayer(recipe, inputs, source, directory, phase="fit")
        r.fit_all()
        if r.reads != ["A", "B"]:
            raise RuntimeError("A/B access sequence is inconsistent")
        write_json({name: {"rank": eraser.removed_rank, "A_training_rms": eraser.training_rms_}
                    for name, eraser in (("leace", r.arms.full_eraser), ("pca64_leace", r.arms.reduced_eraser))},
                   directory / "training_displacement.json")
        local_state[layer] = {k: getattr(r, k) for k in ("arms", "models", "preprocessing_hash", "model_rows",
                                                        "majority_labels", "phase_times")}
        runners[layer] = r
    inventory = inventory_hashes(runners)
    joblib.dump(local_state, private, compress=3)
    hashes = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*"))
              if p.is_file() and p.name != "status.json"}
    write_json({"C_access_count": 0, "layers": layers, "model_count": len(inventory), "models": inventory,
                "training_artifacts": hashes, "private_state_sha256": sha256_file(private), "source_tree": science_tree(),
                "cache_fingerprint": cache["fingerprint"], "fit_seconds": time.monotonic() - start,
                "timestamp_utc": utc_now()}, root / "fit_complete.json")
    write_json({"phase": "fit", "status": "frozen_pending_C", "C_access_count": 0}, root / "status.json")
    print(f"FROZEN: A-selected layer {best['layer']}, layers {layers}, {len(inventory)} B models; C closed.")


def validate_global_freeze(root, config, frozen, selected, inventory):
    expected_layers = list(dict.fromkeys([config["primary_state"], selected["selected"]["layer"]]))
    if (selected["role"] != "A" or selected["B_or_C_used"] or frozen["layers"] != expected_layers or
            selected["layers"] != expected_layers or frozen["C_access_count"] != 0 or
            frozen["models"] != inventory or frozen["model_count"] != len(inventory) or
            len(inventory) != 24 * len(expected_layers)):
        raise RuntimeError("C requires the entire unchanged cross-layer model inventory")
    if (root / "C_opened.json").exists():
        raise RuntimeError("C already opened; verify saved predictions instead")


def evaluate(config):
    start = time.monotonic()
    git = git_provenance()
    root = study_root(config)
    if (root / "C_opened.json").exists():
        raise RuntimeError("C already opened; verify saved predictions instead")
    require_committed_freeze(root)
    study, source, inputs, cache = working_inputs(config)
    frozen, selected = read_json(root / "fit_complete.json"), read_json(root / "candidate_frozen.json")
    if science_tree() != frozen["source_tree"] or cache["fingerprint"] != frozen["cache_fingerprint"]:
        raise ValueError("scientific implementation/cache changed after freezing")
    for name, expected in frozen["training_artifacts"].items():
        check_file(root / name, expected)
    check_file(private_state(config), frozen["private_state_sha256"])
    state = joblib.load(private_state(config))
    runners = {}
    for layer in frozen["layers"]:
        r = LockedLayer({**study, "layer": layer}, inputs, source, root / f"layer_{layer:02d}", phase="evaluate")
        for k, v in state[layer].items():
            setattr(r, k, v)
        runners[layer] = r
    validate_global_freeze(root, config, frozen, selected, inventory_hashes(runners))
    marker = {"model_count": frozen["model_count"], "evaluation_commit": git["git_commit"],
              "fit_complete_sha256": sha256_file(root / "fit_complete.json"), "timestamp_utc": utc_now()}
    with (root / "C_opened.json").open("x", encoding="utf-8") as f:
        json.dump(marker, f, sort_keys=True, indent=2)
    complete = False
    try:
        for r in runners.values():
            r.evaluate_C()
            if r.reads != ["C"]:
                raise RuntimeError("each layer must have exactly one final C scoring block")
        complete = True
    finally:
        write_json({"phase": "evaluate", "status": "predicted_pending_verification" if complete else "engineering_failure_after_C",
                    "C_open_blocks": 1, "seconds": time.monotonic() - start}, root / "status.json")
    print(f"C predictions persisted once for {frozen['model_count']} frozen models; verify from disk.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate", "verify"))
    args = parser.parse_args(argv)
    config = protocol()
    with threadpool_limits(limits=1):
        if args.phase == "fit":
            fit(config)
        elif args.phase == "evaluate":
            evaluate(config)
        else:
            from .cross_reporting import verify_and_report
            verify_and_report(config)


if __name__ == "__main__":
    main()
