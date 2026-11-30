import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mockingbird2027.analysis import cross_encoder as cross
from mockingbird2027.analysis import cross_protocol as protocol
from mockingbird2027.analysis import cross_reporting as reporting
from mockingbird2027.analysis.cross_reporting import decision_flags, paired_comparisons
from mockingbird2027.analysis.probes import ProbeConfig, inner_splits
from mockingbird2027.analysis.validity_splits import cell_id
from test_validity_pipeline import synthetic_study
from test_validity_statistics import gate_inputs, target_row


def test_locked_layer_rejects_leakage_and_repeated_C_reads(synthetic_study):
    config, inputs, source, _ = synthetic_study
    directory = Path("trial") / "L5"
    directory.mkdir(parents=True)
    r = cross.LockedLayer(config, inputs, source, directory, phase="fit")
    with pytest.raises(RuntimeError, match="forbidden"):
        r.role_features("B")
    assert r.role_features("A").shape[0] == 720
    assert r.role_features("B").shape[0] == 360
    with pytest.raises(RuntimeError, match="forbidden"):
        r.role_features("C")
    evaluator = cross.LockedLayer(config, inputs, source, directory, phase="evaluate")
    with pytest.raises(RuntimeError, match="locked"):
        evaluator.role_features("C")
    (directory.parent / "C_opened.json").write_text("{}")
    assert evaluator.role_features("C").shape[0] == 360
    for role in ("A", "B", "C"):
        with pytest.raises(RuntimeError, match="forbidden"):
            evaluator.role_features(role)


def test_secondary_selection_reads_only_A_and_breaks_equal_layer_tie(synthetic_study):
    _, inputs, source, _ = synthetic_study
    ai = source["indices"]["A"]
    a_rows = [inputs.rows[i] for i in ai]
    source["a_cv"] = inner_splits(np.array([r.emotion for r in a_rows]), ProbeConfig(),
                                  np.array([cell_id(r) for r in a_rows]))
    x = np.load(inputs.cache / "layer_05.npy")
    x[source["indices"]["B"]] = np.nan
    x[source["indices"]["C"]] = np.nan
    for i in (3, 5):
        np.save(inputs.cache / f"layer_{i:02d}.npy", x)
    scores, best = cross.selection(inputs, source, {"selection_states": [5, 3]})
    assert len(scores) == 6 and best["layer"] == 3


def test_complete_cross_layer_inventory_required_and_C_cannot_reopen(tmp_path):
    layers = [5, 7]
    inventory = {f"L{layer:02d}__{i}": str(i) for layer in layers for i in range(24)}
    frozen = {"layers": layers, "model_count": 48, "models": inventory, "C_access_count": 0}
    selected = {"layers": layers, "role": "A", "selected": {"layer": 7}, "B_or_C_used": False}
    config = {"primary_state": 5}
    cross.validate_global_freeze(tmp_path, config, frozen, selected, inventory)
    for change in ({"model_count": 24}, {"layers": [5]}, {"C_access_count": 1}):
        with pytest.raises(RuntimeError, match="entire"):
            cross.validate_global_freeze(tmp_path, config, {**frozen, **change}, selected, inventory)
    with pytest.raises(RuntimeError, match="entire"):
        cross.validate_global_freeze(tmp_path, config, frozen, selected, {**inventory, next(iter(inventory)): "different"})
    (tmp_path / "C_opened.json").write_text("{}")
    with pytest.raises(RuntimeError, match="already opened"):
        cross.validate_global_freeze(tmp_path, config, frozen, selected, inventory)


def test_protocol_change_fails_before_model_access(tmp_path, monkeypatch):
    edited = tmp_path / "config.json"
    edited.write_text('{"ceiling": 0.6}')
    monkeypatch.setattr(protocol, "CONFIG", edited)
    monkeypatch.setattr(protocol.subprocess, "check_output", lambda *a, **k: b'{"ceiling": 0.55}')
    with pytest.raises(ValueError, match="pre-fitting protocol"):
        protocol.protocol()


def test_uncertainty_or_incompetence_is_not_clear_recovery(gate_inputs):
    recipe, metrics = gate_inputs
    target_row(metrics)["macro_f1_upper_95"] = .57
    assert decision_flags(metrics, recipe, "pca64_leace", {"linear": .49, "rbf_svm": .50})["decision"] == "INCONCLUSIVE_PRECISION"
    target_row(metrics, "rbf_svm")["macro_f1"] = .58
    flags = decision_flags(metrics, recipe, "pca64_leace", {"linear": .50, "rbf_svm": .55})
    assert flags["nonlinear_veto"] and not flags["clear_primary_residual"]
    assert decision_flags(metrics, recipe, "pca64_leace", {"linear": .50, "rbf_svm": .55001})["clear_primary_residual"]
    target_row(metrics, "rbf_svm", arm="original")["macro_f1"] = .59
    assert not decision_flags(metrics, recipe, "pca64_leace", {"linear": .5, "rbf_svm": .56})["clear_primary_residual"]


def test_paired_contrasts_subtract_within_shared_draws(gate_inputs):
    _, metrics = gate_inputs
    draws = {f"{r['arm']}__{r['probe']}__statement": (np.array([.5, .6, .7]), None)
             for r in metrics if r["attribute"] == "statement"}
    new = {k: (v[0] + (.1 if k.startswith("pca64_leace") else 0), None) for k,v in draws.items()}
    records = paired_comparisons(metrics, metrics, new, draws, [.025,.975])
    assert len(records) == 10
    for r in records:
        expected = {"pca64_leace": .1, "incremental_reduction": -.1}.get(r["measure"], 0)
        assert r["paired_lower_95"] == pytest.approx(expected)
        assert r["paired_upper_95"] == pytest.approx(expected)


def test_staged_fit_commit_evaluate_and_read_only_verification(synthetic_study, monkeypatch):
    recipe, inputs, source, path = synthetic_study
    root = Path("results")
    reference = root / "reference"
    reference.mkdir(parents=True)
    for name in ("roles.parquet", "probe_cv.parquet"):
        shutil.copyfile("roles.parquet" if name == "roles.parquet" else "cv.parquet", reference / name)
    old = cross.ValidityRunner(recipe, inputs, source, reference)
    old.fit_all()
    old.evaluate_C()
    cfg = {"run": "replication", "reference_run": "reference", "reference_commit": "reference",
           "primary_state": 5, "selection_states": [3, 5], "a_cv_sha256": "synthetic",
           "statement_lower_quantile": .025, "paired_difference_quantiles": [.025, .975]}
    shutil.copyfile(inputs.cache / "layer_05.npy", inputs.cache / "layer_03.npy")
    a = [inputs.rows[i] for i in source["indices"]["A"]]
    source["a_cv"] = inner_splits(np.array([r.emotion for r in a]), ProbeConfig(), np.array([cell_id(r) for r in a]))
    meta = {"git_commit": "synthetic", "fingerprint": "synthetic"}
    (inputs.cache / "metadata.json").write_text(json.dumps(meta))
    for module in (cross, reporting):
        monkeypatch.setattr(module, "working_inputs", lambda _: (recipe, source, inputs, meta))
        monkeypatch.setattr(module, "historical_inputs", lambda _: 0)
    for key, value in (("CONFIG", path), ("PROTOCOL", Path("protocol.md")), ("A_CV", Path("cv.parquet")), ("CACHE", inputs.cache)):
        monkeypatch.setattr(cross, key, value)
    monkeypatch.setattr(cross, "science_tree", lambda: "synthetic-tree")
    monkeypatch.setattr(cross, "git_provenance", lambda: {"git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()})
    subprocess.run(["git", "init", "-q"], check=True)
    shutil.copyfile(Path(__file__).parents[1] / ".gitattributes", ".gitattributes")
    commit = ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-q"]
    subprocess.run([*commit, "--allow-empty", "-m", "fixture"], check=True)
    cross.fit(cfg)
    assert not (root / cfg["run"] / "C_opened.json").exists()
    with pytest.raises(subprocess.CalledProcessError):
        cross.evaluate(cfg)
    subprocess.run(["git", "add", "results/replication"], check=True)
    subprocess.run([*commit, "-m", "synthetic freeze"], check=True)
    cross.evaluate(cfg)
    with pytest.raises(RuntimeError, match="already opened"):
        cross.evaluate(cfg)
    reporting.verify_and_report(cfg)
    reporting.verify_and_report(cfg)
    summary = json.loads((root / cfg["run"] / "verification.json").read_text())
    assert summary["model_count"] == 48 and set(summary["per_layer"]) == {"3", "5"}
