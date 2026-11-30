"""Verify saved predictions (no scoring or refitting) and report all cross-encoder outcomes."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..data.manifest import write_json
from .cross_encoder import study_root, working_inputs
from .cross_protocol import check_file, historical_inputs, read_json
from .m3 import read_csv, sha256_file, write_csv
from .validity_reporting import typed_metrics, verify_validity
from .validity_statistics import validity_decision


def statement_draws(root, reference, clusters, counts):
    """Rebuild draws independently using binary class counts, aligned by utterance ID."""
    data = defaultdict(dict)
    for row in pq.read_table(root / "predictions.parquet").to_pylist():
        if not row["model_id"].endswith("__statement"):
            continue
        group = data[row["model_id"]]
        if row["utterance_id"] in group:
            raise ValueError("duplicate final prediction")
        group[row["utterance_id"]] = row
    result, actor_rows = {}, []
    for key, group in data.items():
        if set(group) != set(reference):
            raise ValueError("paired statement prediction IDs differ")
        ordered = [group[i] for i in reference]
        if any((r["speaker_id"], r["gold_label"]) != reference[r["utterance_id"]] for r in ordered):
            raise ValueError("inconsistent paired actor/statement labels")
        y = np.array([int(r["gold_label"]) for r in ordered])
        p = np.array([int(r["predicted_label"]) for r in ordered])
        if set(y) != {1, 2} or not set(p) <= {1, 2}:
            raise ValueError("statement predictions outside the two-label inventory")
        actors = np.array([r["speaker_id"] for r in ordered])
        cells = np.array([[np.count_nonzero((actors == actor) & (y == i) & (p == j))
                           for i, j in ((1, 1), (1, 2), (2, 1), (2, 2))] for actor in clusters])
        for actor, (a, b, c, d) in zip(clusters, cells, strict=True):
            actor_rows.append({"model_id": key, "actor": str(actor), "n11": a, "n12": b, "n21": c, "n22": d})
        a, b, c, d = (counts @ cells).T
        den1, den2 = 2*a+b+c, 2*d+b+c
        macro = (np.divide(a, den1, out=np.zeros_like(a, dtype=float), where=den1 != 0) +
                 np.divide(d, den2, out=np.zeros_like(d, dtype=float), where=den2 != 0))
        result[key] = (macro, (a+d)/(a+b+c+d))
    if len(result) != 8:
        raise ValueError("missing statement conditions")
    return result, actor_rows


def decision_flags(metrics, recipe, candidate, lower=None):
    policy = dict(recipe)
    if candidate == "leace":
        policy.update(primary_arm="leace", incremental_reference="original",
                      validity={**policy["validity"], "collateral_comparisons": [["original", "leace"]]})
    gate = validity_decision(metrics, policy)
    checks = gate["probe_checks"]
    competent = all(item["original_competent"] and item["pca_only_competent"] for item in checks.values())
    return {"decision": gate["decision"], "incremental_reference": policy["incremental_reference"],
            "probe_checks": checks, "collateral": gate["collateral"], "nonlinear_veto": gate["nonlinear_veto"],
            "compression_only_screen": gate["pca_alone_meets_absence_screen"] if candidate != "leace" else None,
            "primary_lower_f1": lower,
            "clear_primary_residual": None if lower is None else bool(
                competent and any(x > policy["validity"]["after_max_macro_f1"] for x in lower.values()))}


def paired_comparisons(metrics, historical_metrics, draws, historical_draws, quantiles):
    rows = []
    for probe in ("linear", "rbf_svm"):
        def measurements(table, samples):
            items = {}
            for row in table:
                if row["probe"] == probe and row["attribute"] == "statement":
                    key = f"{row['arm']}__{probe}__statement"
                    items[row["arm"]] = float(row["macro_f1"]), samples[key][0]
            items["incremental_reduction"] = tuple(a-b for a, b in zip(items["pca64"], items["pca64_leace"], strict=True))
            return items
        old, new = measurements(historical_metrics, historical_draws), measurements(metrics, draws)
        for measure, (score, boot) in new.items():
            ref, ref_boot = old[measure]
            low, high = np.quantile(boot-ref_boot, quantiles, method="linear")
            rows.append({"probe": probe, "measure": measure, "wavlm": ref, "wav2vec": score,
                         "wav2vec_minus_wavlm": score-ref, "paired_lower_95": low, "paired_upper_95": high})
    return rows


def verify_and_report(config):
    root = study_root(config)
    existing = root / "output_sha256.json"
    if existing.exists():
        for name, value in read_json(existing).items():
            check_file(root / name, value)
    study, source, inputs, _ = working_inputs(config)
    historical_count = historical_inputs(config)
    freeze, opened = read_json(root / "fit_complete.json"), read_json(root / "C_opened.json")
    check_file(root / "fit_complete.json", opened["fit_complete_sha256"])
    for name, h in freeze["training_artifacts"].items():
        check_file(root / name, h)
    if opened["timestamp_utc"] <= freeze["timestamp_utc"] or opened["model_count"] != freeze["model_count"]:
        raise ValueError("invalid cross-layer evaluation chronology or inventory")
    ref = Path("results") / config["reference_run"]
    with np.load(ref / "bootstrap_clusters.npz", allow_pickle=False) as archive:
        clusters, counts = archive["speakers"], archive["counts"]
    c_rows = [inputs.rows[i] for i in source["indices"]["C"]]
    truth = {r.utterance_id: (r.speaker_id, str(r.statement_id)) for r in c_rows}
    old, _ = statement_draws(ref, truth, clusters, counts)
    target, all_collateral, decisions, checks, all_actor = [], [], {}, {}, []
    for layer in freeze["layers"]:
        directory = root / f"layer_{layer:02d}"
        recipe = {**study, "layer": layer}
        checks[str(layer)] = verify_validity(directory, inputs)
        metrics = typed_metrics(directory / "metrics.csv")
        draws, actor_rows = statement_draws(directory, truth, clusters, counts)
        all_actor.extend({"layer": layer, **row} for row in actor_rows)
        saved = defaultdict(list)
        for row in pq.read_table(directory / "bootstrap_scores.parquet").to_pylist():
            saved[row["model_id"]].append(row)
        for key, (f1, acc) in draws.items():
            saved[key].sort(key=lambda row: row["draw"])
            np.testing.assert_allclose(f1, [r["macro_f1"] for r in saved[key]], atol=1e-12, rtol=0)
            np.testing.assert_allclose(acc, [r["accuracy"] for r in saved[key]], atol=1e-12, rtol=0)
        with np.load(directory / "bootstrap_clusters.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(clusters, archive["speakers"])
            np.testing.assert_array_equal(counts, archive["counts"])
        lower = None
        if layer == config["primary_state"]:
            lower = {p: float(np.quantile(draws[f"pca64_leace__{p}__statement"][0], config["statement_lower_quantile"]))
                     for p in ("linear", "rbf_svm")}
            paired = paired_comparisons(metrics, typed_metrics(ref / "metrics.csv"), draws, old,
                                        config["paired_difference_quantiles"])
        decisions[str(layer)] = {a: decision_flags(metrics, recipe, a, lower if a == "pca64_leace" else None)
                                 for a in ("leace", "pca64_leace")}
        lookup = {(r["arm"], r["attribute"]): r for r in metrics if r["probe"] == "linear"}
        for before, after in [("original", "leace"), *recipe["validity"]["collateral_comparisons"]]:
            for attribute in recipe["attributes"]:
                b, a = lookup[before, attribute], lookup[after, attribute]
                all_collateral.append({"layer": layer, "before_arm": before, "after_arm": after, "attribute": attribute,
                                       "before_f1": b["macro_f1"], "after_f1": a["macro_f1"],
                                       "f1_change": a["macro_f1"]-b["macro_f1"],
                                       "before_accuracy": b["accuracy"], "after_accuracy": a["accuracy"]})
        for r in metrics:
            if r["attribute"] == "statement":
                target.append({"layer": layer, **{k: r[k] for k in ("arm", "probe", "macro_f1", "accuracy",
                               "macro_f1_upper_95", "accuracy_upper_95")},
                               "primary_f1_lower_adjusted": lower[r["probe"]] if lower and r["arm"] == "pca64_leace" else None})
    verification = {"status": "pass", "historical_payloads_verified": historical_count,
                    "model_count": freeze["model_count"], "C_open_blocks": 1,
                    "C_evaluation_commit": opened["evaluation_commit"], "shared_cluster_counts_verified": True,
                    "independent_statement_draws_verified": True, "per_layer": checks}
    if existing.exists():
        if decisions != read_json(root / "decision.json") or verification != read_json(root / "verification.json"):
            raise ValueError("recomputed decisions or verification differ from frozen outputs")
        for name, records in (("target_validity.csv", target), ("paired_encoder_differences.csv", paired),
                              ("collateral.csv", all_collateral), ("actor_counts.csv", all_actor)):
            expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in records]
            if expected != read_csv(root / name):
                raise ValueError(f"{name} cannot be reproduced from the frozen predictions")
        print("Read-only verification passed:", verification["model_count"], "models")
        return
    for name, records in (("target_validity.csv", target), ("paired_encoder_differences.csv", paired),
                          ("collateral.csv", all_collateral), ("actor_counts.csv", all_actor)):
        write_csv(records, root / name)
    write_json(decisions, root / "decision.json")
    write_json(verification, root / "verification.json")
    status = read_json(root / "status.json")
    write_json({**status, "phase": "verified", "status": "complete", "downstream_experiments_started": False},
               root / "status.json")
    lines = ["# Cross-encoder statement validation", "", "Frozen wav2vec 2.0 Base on the existing RAVDESS roles.",
             "One shared C opening; all bounds condition on the fitted diagnostics. State 5 is primary.", "",
             "| State | Representation | Probe | F1 | Accuracy | F1 U95 | Acc. U95 |",
             "|---:|---|---|---:|---:|---:|---:|"]
    for r in target:
        lines.append(f"| {r['layer']} | {r['arm']} | {r['probe']} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} | "
                     f"{r['macro_f1_upper_95']:.4f} | {r['accuracy_upper_95']:.4f} |")
    for layer, d in decisions.items():
        for arm, flags in d.items():
            lines.append(f"\nState {layer}, {arm}: **{flags['decision']}**.")
            if flags["primary_lower_f1"]:
                lines.append(f"Primary adjusted lower F1: {flags['primary_lower_f1']}; "
                             f"clear residual recovery: {flags['clear_primary_residual']}.")
    lines += ["", "All preservation checks, precision flags and paired differences are in the CSV/JSON artifacts.",
              "No new WavLM fit, reliance test, OOD retraining or independent corpus evaluation was performed.", ""]
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    write_json({p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()},
               existing)
    print(verification)
    for k, v in decisions.items():
        print("Layer", k, {a: (f["decision"], f["primary_lower_f1"], f["clear_primary_residual"]) for a, f in v.items()})
