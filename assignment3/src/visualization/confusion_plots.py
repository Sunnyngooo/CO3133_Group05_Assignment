"""Raw and row-normalized confusion plots."""
import numpy as np
from assignment3.src.visualization.common import plt, display_name

def plot_confusion_matrix(run, output, normalize=True):
    counts = np.asarray(run["report"]["confusion_matrix"])
    totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    fig, axis = plt.subplots(figsize=(12, 11), constrained_layout=True)
    values = normalized if normalize else counts
    maximum = 1 if normalize else max(1, counts.max())
    heat = axis.imshow(values, vmin=0, vmax=maximum, cmap="Blues")
    for i in range(len(run["labels"])):
        for j in range(len(run["labels"])):
            if counts[i, j]:
                axis.text(j, i, f"{values[i,j]:.2f}" if normalize else str(counts[i,j]),
                          ha="center", va="center", fontsize=5.5,
                          color="white" if values[i,j] > maximum * 0.55 else "black")
    positions = range(len(run["labels"]))
    axis.set_xticks(positions, run["labels"], rotation=90)
    axis.set_yticks(positions, run["labels"])
    axis.set(xlabel="Predicted", ylabel="True", title=f"{display_name(run)} - validation ({'normalized' if normalize else 'counts'}; blank cells = 0)")
    fig.colorbar(heat, ax=axis, label="Fraction within true class" if normalize else "Samples")
    fig.savefig(output, dpi=160)
    plt.close(fig)
