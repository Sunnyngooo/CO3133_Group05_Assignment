"""Export validation tables/figures from completed runs; never run a model."""

import argparse
import csv
import json
from pathlib import Path
import sys
import traceback
from html import escape

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.src.metrics.results import load_run_results, validate_comparison, prediction_cases
from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.io import write_json
from assignment3.src.visualization.results import (
    plot_learning_curves, plot_confusion_matrix, plot_model_comparison,
    plot_per_class_f1, plot_per_class_comparison, plot_parameter_comparison,
    plot_prediction_gallery, plot_prediction_samples, display_name,
)


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report_index(runs, output, gallery_files):
    """Write a standalone local HTML index; images link to full-resolution PNGs."""
    def picture(path, title):
        url = escape(path.as_posix(), quote=True)
        return f'<h3>{escape(title)}</h3><a href="{url}"><img src="{url}" alt="{escape(title, quote=True)}"></a>'
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
             '<title>A3 validation visualizations</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#243043}',
             'img{max-width:100%;height:auto;border:1px solid #ddd}table{border-collapse:collapse}',
             'td,th{padding:10px;border:1px solid #ddd}h2{margin-top:48px}</style>',
             '<h1>Assignment 3 - Validation results</h1>',
             '<p>Saved checkpoint predictions; no test-set evaluation or new training.</p>',
             '<table><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Best epoch</th></tr>']
    for run in runs:
        row = run["table_row"]
        parts.append(f'<tr><td>{escape(display_name(run))}</td><td>{row["accuracy"]:.2%}</td>'
                     f'<td>{row["macro_f1"]:.2%}</td><td>{row["best_epoch"]}</td></tr>')
    parts.extend(['</table><p>* Warm-start continuation; inspect the boundary in the learning curves. '
                  'Reported continuation time covers only the new segment. Single-seed results are not significance tests.</p>',
                  '<h2>Overview</h2>'])
    for filename, title in (("comparison.png", "Accuracy and macro-F1"),
                            ("per_class_comparison.png", "Per-class F1"),
                            ("parameters.png", "Parameter counts")):
        parts.append(picture(Path(filename), title))
    for run in runs:
        name = run["table_row"]["run_name"]
        parts.append(f'<h2>{escape(display_name(run))}</h2><p>Run: {escape(name)}</p>')
        for suffix, title in (("learning_curves", "Learning curves"),
                              ("cm_raw", "Confusion matrix (counts)"),
                              ("cm_normalized", "Confusion matrix (row-normalized)"),
                              ("per_class_f1", "Per-class F1 and validation support"),
                              ("prediction_examples", "Correct and incorrect prediction examples")):
            parts.append(picture(Path("figures") / f"{name}_{suffix}.png", title))
    if gallery_files:
        parts.append('<h2>Image/headline prediction cases</h2><p>Observed correctness groups; '
                     'manual semantic review is needed before labeling support or conflict.</p>')
        for name, filename in gallery_files.items():
            parts.append(picture(Path(filename), name.replace("_", " ")))
    parts.append('</html>')
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")


def export_results(run_dirs, output, case_runs=None, example_limit=20, gallery_limit=4):
    if not 1 <= gallery_limit <= 8:
        raise ValueError("Gallery limit must be between 1 and 8")
    runs = [load_run_results(path) for path in run_dirs]
    if not runs or len({run["folder"] for run in runs}) != len(runs):
        raise ValueError("Provide at least one run; repeated runs are not allowed")
    if len({run["table_row"]["run_name"] for run in runs}) != len(runs):
        raise ValueError("Run names must be unique")
    validate_comparison(runs)
    cases = None
    if case_runs:
        by_name = {run["table_row"]["run_name"]: run for run in runs}
        cases = prediction_cases(*(by_name[name] for name in case_runs), limit=example_limit)
    output = resolve_path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "exporting"})
    try:
        write_csv(output / "comparison.csv", [run["table_row"] for run in runs])
        figures = output / "figures"
        figures.mkdir()
        write_json(output / "comparison.json", [run["table_row"] for run in runs])
        plot_model_comparison(runs, output / "comparison.png")
        plot_per_class_comparison(runs, output / "per_class_comparison.png")
        plot_parameter_comparison(runs, output / "parameters.png")
        lines = ["# Validation results", "", "| Run | Accuracy | Macro-F1 | Best epoch | Time scope |",
                 "|---|---:|---:|---:|---|"]
        for run in runs:
            row = run["table_row"]
            lines.append(f"| {row['run_name']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | {row['best_epoch']} | {row['time_scope']} |")
            folder = output / row["run_name"]
            folder.mkdir()
            write_json(folder / "metrics.json", run["report"])
            write_csv(folder / "per_class.csv", run["report"]["per_class"])
            cm_rows = [{"true_label": label, **dict(zip(run["labels"], values))}
                       for label, values in zip(run["labels"], run["report"]["confusion_matrix"])]
            write_csv(folder / "confusion_matrix.csv", cm_rows)
            write_csv(folder / "predictions.csv", [
                {"sample_id": sample["sample_id"], "label_id": sample["label_id"],
                 "prediction": guess, "correct": guess == sample["label_id"]}
                for sample, guess in zip(run["rows"], run["predictions"]["y_pred"])])
            name = row["run_name"]
            plot_learning_curves(run, figures / f"{name}_learning_curves.png")
            plot_confusion_matrix(run, figures / f"{name}_cm_raw.png", normalize=False)
            plot_confusion_matrix(run, figures / f"{name}_cm_normalized.png")
            plot_per_class_f1(run, figures / f"{name}_per_class_f1.png")
            selected = plot_prediction_samples(run, figures / f"{name}_prediction_examples.png")
            write_json(folder / "prediction_example_ids.json", selected)
        lines.extend(["", "Scores are validation results, not test results or multi-seed estimates.",
                      "Warm-start continuation rows include inherited epochs; reported time covers only the new segment.",
                      "Observed correctness groups do not establish causal support/conflict."])
        (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        gallery_files = {}
        if cases:
            write_json(output / "prediction_cases.json", cases)
            gallery_dir = output / "prediction_galleries"
            gallery_dir.mkdir()
            selected_ids = {}
            for name, group in cases["groups"].items():
                relative = Path("prediction_galleries") / f"{name}.png"
                selected_ids[name] = plot_prediction_gallery(name, group, runs[0]["labels"],
                                                            output / relative, limit=gallery_limit)
                gallery_files[name] = relative.as_posix()
            write_json(output / "gallery_manifest.json", {"fusion_run": cases["fusion_run"],
                       "selected_sample_ids": selected_ids, "selection": "first examples in manifest order",
                       "note": "Observed correctness groups, not causal or human-reviewed modality labels"})
        write_report_index(runs, output, gallery_files)
        write_json(output / "sources.json", [{"run_dir": run["folder"],
            "provenance": run["config"]["provenance"], "continuation": run["config"].get("continuation")}
            for run in runs])
        write_json(output / "status.json", {"state": "complete", "split": "validation", "runs": len(runs)})
    except BaseException:
        write_json(output / "status.json", {"state": "failed"})
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="New folder; existing reports are never overwritten")
    parser.add_argument("--case-runs", nargs=3, metavar=("IMAGE_RUN", "TEXT_RUN", "FUSION_RUN"),
                        help="Three names from run-dirs, for manual review examples")
    parser.add_argument("--example-limit", type=int, default=20)
    parser.add_argument("--gallery-limit", type=int, default=4, help="Images per case group, from 1 to 8")
    args = parser.parse_args(argv)
    output = export_results(args.run_dirs, args.output, args.case_runs, args.example_limit, args.gallery_limit)
    print(f"Validation report exported: {output}")


if __name__ == "__main__":
    main()
