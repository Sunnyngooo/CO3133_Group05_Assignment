"""Comparison figures and backwards-compatible plotting exports."""
import numpy as np
from matplotlib.ticker import PercentFormatter
from assignment3.src.visualization.common import plt, display_name
from assignment3.src.visualization.learning_curve import plot_learning_curves
from assignment3.src.visualization.confusion_plots import plot_confusion_matrix
from assignment3.src.visualization.prediction_sample import plot_prediction_gallery, plot_prediction_samples

def plot_model_comparison(runs, output):
    fig, axis = plt.subplots(figsize=(10, max(4, len(runs) * 0.9)), constrained_layout=True)
    positions = np.arange(len(runs))
    for offset, metric, label in ((-0.18, "accuracy", "Accuracy"), (0.18, "macro_f1", "Macro-F1")):
        bars = axis.barh(positions + offset, [run["report"][metric] for run in runs], height=0.36, label=label)
        axis.bar_label(bars, labels=[f"{run['report'][metric]:.2%}" for run in runs], padding=4, fontsize=9)
    axis.set_yticks(positions, [display_name(run) for run in runs])
    axis.set(xlim=(0, 1), xlabel="Validation score", title="Saved validation results (single runs)")
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.legend()
    if any(run["config"].get("continuation") for run in runs):
        fig.supxlabel("* Warm-start continuation; see source history and report notes.", fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_per_class_f1(run, output):
    rows = run["report"]["per_class"]
    fig, axis = plt.subplots(figsize=(10, max(4, len(rows) * 0.35)), constrained_layout=True)
    bars = axis.barh(range(len(rows)), [row["f1"] for row in rows], color="#3175a8")
    axis.set_yticks(range(len(rows)), [f"{row['label']} (n={row['support']})" for row in rows])
    axis.bar_label(bars, labels=[f"{row['f1']:.1%}" for row in rows], padding=3, fontsize=8)
    axis.set(xlim=(0, 1.1), xlabel="Validation F1", title=f"{display_name(run)} - per-class F1")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.2)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_per_class_comparison(runs, output):
    values = np.asarray([[row["f1"] for row in run["report"]["per_class"]] for run in runs]).T
    rows = runs[0]["report"]["per_class"]
    fig, axis = plt.subplots(figsize=(max(8, len(runs) * 2), max(4, len(rows) * 0.4)), constrained_layout=True)
    heat = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set_xticks(range(len(runs)), [display_name(run) for run in runs], rotation=20, ha="right")
    axis.set_yticks(range(len(rows)), [f"{row['label']} (n={row['support']})" for row in rows])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            axis.text(j, i, f"{values[i,j]:.1%}", ha="center", va="center", fontsize=9,
                      color="white" if values[i,j] > 0.55 else "black")
    axis.set_title("Per-class F1 - same validation samples")
    fig.colorbar(heat, ax=axis, label="F1")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_parameter_comparison(runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, len(runs) * 0.7)), constrained_layout=True)
    for axis, key, scale, label in ((axes[0], "total_params", 1e6, "Total parameters (millions)"),
                                    (axes[1], "trainable_params", 1e3, "Trainable parameters (thousands)")):
        values = [run["table_row"][key] / scale for run in runs]
        bars = axis.barh(range(len(runs)), values, color="#4b9d72")
        axis.set_yticks(range(len(runs)), [display_name(run) for run in runs])
        axis.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        axis.set_xlim(0, max(values) * 1.2 if max(values) else 1)
        axis.set_xlabel(label)
        axis.invert_yaxis()
    fig.suptitle("Model size - frozen encoders included in total parameters")
    fig.savefig(output, dpi=160)
    plt.close(fig)
