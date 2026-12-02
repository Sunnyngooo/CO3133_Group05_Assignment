"""Validate saved validation predictions and assemble reports without model inference."""

import hashlib
import json
import math
from pathlib import Path

from assignment3.src.utils.config import resolve_path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classification_report(truth, predicted, labels):
    """Return a count confusion matrix and metrics, including absent classes."""
    if not truth or len(truth) != len(predicted):
        raise ValueError("Prediction vectors must be nonempty and have equal lengths")
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for actual, guess in zip(truth, predicted):
        if any(type(value) is not int or not 0 <= value < n for value in (actual, guess)):
            raise ValueError("Labels must be integer IDs within the label mapping")
        cm[actual][guess] += 1
    per_class = []
    for i, label in enumerate(labels):
        support = sum(cm[i])
        guessed = sum(row[i] for row in cm)
        precision = cm[i][i] / guessed if guessed else 0.0
        recall = cm[i][i] / support if support else 0.0
        denominator = support + guessed
        per_class.append({"label_id": i, "label": label, "support": support,
                          "precision": precision, "recall": recall,
                          "f1": 2 * cm[i][i] / denominator if denominator else 0.0})
    return {"accuracy": sum(cm[i][i] for i in range(n)) / len(truth),
            "macro_f1": sum(row["f1"] for row in per_class) / n,
            "per_class": per_class, "confusion_matrix": cm}


def load_run_results(run_dir):
    """Reject incomplete, stale or misaligned artifacts before reporting metrics."""
    folder = resolve_path(run_dir)
    status = read_json(folder / "status.json")
    if status.get("state") != "complete":
        raise ValueError(f"Only completed training runs can be reported: {folder}")
    config = read_json(folder / "config.json")
    summary = read_json(folder / "summary.json")
    predictions = read_json(folder / "best_validation_predictions.json")
    history = read_json(folder / "history.json")
    prepared = config["prepared_data"]
    provenance = config["provenance"]
    for key, expected in (("validation_manifest", provenance["manifest_sha256"]["validation"]),
                          ("label_mapping", provenance["label_mapping_sha256"])):
        digest = hashlib.sha256(resolve_path(prepared[key]).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Saved data hash no longer matches: {key}")
    mapping = read_json(resolve_path(prepared["label_mapping"]))
    if not mapping or any(type(value) is not int for value in mapping.values()) or sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Label mapping must contain contiguous unique integer IDs")
    labels = sorted(mapping, key=mapping.get)
    rows = [json.loads(line) for line in resolve_path(prepared["validation_manifest"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids) or any(row["split"] != "validation" for row in rows):
        raise ValueError("Validation manifest has duplicate IDs or an unexpected split")
    if any(mapping.get(row["label"]) != row["label_id"] for row in rows):
        raise ValueError("Validation manifest disagrees with label mapping")
    if predictions["sample_ids"] != ids or predictions["y_true"] != [row["label_id"] for row in rows]:
        raise ValueError(f"Prediction IDs/labels do not match validation manifest: {folder}")
    report = classification_report(predictions["y_true"], predictions["y_pred"], labels)
    for key in ("accuracy", "macro_f1"):
        value = summary["validation"][key]
        if not math.isfinite(value) or not math.isclose(value, report[key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Recomputed {key} disagrees with summary: {folder}")
    best = summary["best_epoch"]
    if predictions["epoch"] != best or history["best_epoch"] != best:
        raise ValueError(f"Best epoch differs between run artifacts: {folder}")
    records = history["history"]
    if not records:
        raise ValueError("Completed runs must have nonempty training history")
    if records:
        if [row["epoch"] for row in records] != list(range(1, len(records) + 1)):
            raise ValueError("History epochs must be consecutive starting at one")
        if len(records) != summary["epochs_completed"] or not 1 <= best <= len(records):
            raise ValueError("History length or selected epoch disagrees with summary")
        for key in ("accuracy", "macro_f1", "loss"):
            observed = records[best - 1]["val_metrics"][key]
            expected = summary["validation"][key]
            if not math.isfinite(observed) or not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"History best {key} disagrees with summary")
    if config["model"]["name"] != summary["model"]:
        raise ValueError("Model name differs between config and summary")
    if not resolve_path(summary["checkpoint"]).is_file():
        raise ValueError(f"Checkpoint not found: {summary['checkpoint']}")
    continuation = config.get("continuation")
    row = {"run_name": folder.name, "model": summary["model"], "split": "validation",
           "accuracy": report["accuracy"], "macro_f1": report["macro_f1"],
           "loss": summary["validation"]["loss"], "best_epoch": best,
           "epochs_completed": summary["epochs_completed"], **summary["parameter_counts"],
           "training_and_validation_seconds": summary["training_and_validation_seconds"],
           "peak_cuda_memory_allocated": summary.get("peak_cuda_memory_allocated"),
           "continuation": bool(continuation),
           "time_scope": "continuation segment only" if continuation else "whole run",
           "parent_recorded_seconds": continuation.get("parent_recorded_seconds") if continuation else None}
    return {"folder": str(folder), "config": config, "summary": summary, "predictions": predictions,
            "history": history, "rows": rows, "labels": labels, "report": report, "table_row": row}


def validate_comparison(runs):
    """Ensure reports compare the same samples and frozen encoder preprocessing."""
    first = runs[0]
    for run in runs[1:]:
        if run["predictions"]["sample_ids"] != first["predictions"]["sample_ids"] or run["labels"] != first["labels"]:
            raise ValueError("Runs must share validation IDs and label mapping")
        if run["predictions"]["y_true"] != first["predictions"]["y_true"]:
            raise ValueError("Runs must share ground-truth labels")
        for split in ("train", "validation", "test"):
            if run["config"]["provenance"]["manifest_sha256"][split] != first["config"]["provenance"]["manifest_sha256"][split]:
                raise ValueError(f"Fixed split hash differs across runs: {split}")
        for key in ("image_encoder", "image_weights", "text_encoder", "text_revision"):
            if run["config"]["model"][key] != first["config"]["model"][key]:
                raise ValueError(f"Encoder setting differs across runs: {key}")
        if run["config"]["data"]["max_length"] != first["config"]["data"]["max_length"]:
            raise ValueError("Tokenizer max_length differs across runs")


def prediction_cases(image_run, text_run, fusion_run, limit=20):
    """Observed correctness groups for manual review; these are not causal labels."""
    if limit < 1:
        raise ValueError("Example limit must be positive")
    validate_comparison([image_run, text_run, fusion_run])
    expected = ("image_only", "text_only")
    if (image_run["summary"]["model"], text_run["summary"]["model"]) != expected:
        raise ValueError("Cases require image-only and text-only reference runs")
    if fusion_run["summary"]["model"] not in ("concat", "cross_attention"):
        raise ValueError("Cases require a fusion run")
    groups = {name: {"count": 0, "examples": []} for name in (
        "text_wrong_fusion_right", "image_wrong_fusion_right",
        "any_unimodal_right_fusion_wrong", "all_wrong", "all_right")}
    for i, sample in enumerate(fusion_run["rows"]):
        truth = sample["label_id"]
        guesses = [run["predictions"]["y_pred"][i] for run in (image_run, text_run, fusion_run)]
        image_ok, text_ok, fusion_ok = [guess == truth for guess in guesses]
        flags = (not text_ok and fusion_ok, not image_ok and fusion_ok,
                 (image_ok or text_ok) and not fusion_ok,
                 not any((image_ok, text_ok, fusion_ok)), all((image_ok, text_ok, fusion_ok)))
        for (name, group), selected in zip(groups.items(), flags):
            if selected:
                group["count"] += 1
                if len(group["examples"]) < limit:
                    group["examples"].append({"sample_id": sample["sample_id"], "headline": sample["headline"],
                        "image_path": sample["image_path"], "truth": truth,
                        "image_prediction": guesses[0], "text_prediction": guesses[1], "fusion_prediction": guesses[2],
                        "relation": "", "reviewer": "", "notes": ""})
    for group in groups.values():
        group["fraction"] = group["count"] / len(fusion_run["rows"])
    return {"fusion_run": fusion_run["table_row"]["run_name"], "sample_count": len(fusion_run["rows"]),
            "note": "Groups may overlap. Examples follow manifest order; manually review before calling support/conflict.",
            "groups": groups}
