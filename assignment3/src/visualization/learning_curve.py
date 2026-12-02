"""Training/validation curves and checkpoint boundaries."""
from assignment3.src.visualization.common import plt, display_name

def plot_learning_curves(run, output):
    history = run["history"]["history"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for axis, key in zip(axes, ("loss", "accuracy", "macro_f1")):
        for source, label in (("train_metrics", "train"), ("val_metrics", "validation")):
            axis.plot([row["epoch"] for row in history], [row[source][key] for row in history], label=label)
        axis.axvline(run["summary"]["best_epoch"], color="gray", linestyle=":", label="selected epoch")
        continuation = run["config"].get("continuation")
        if continuation:
            axis.axvline(continuation["from_epoch"] + 0.5, color="red", linestyle="--", label="warm-start boundary")
        axis.set(xlabel="Epoch", ylabel=key, title=key)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{display_name(run)} | {run['table_row']['run_name']}", fontsize=11)
    fig.savefig(output, dpi=160)
    plt.close(fig)
