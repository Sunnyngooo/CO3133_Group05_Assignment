"""Image/headline prediction examples for manual error analysis."""
from pathlib import Path
import textwrap
from PIL import Image, ImageOps
from assignment3.src.utils.config import resolve_path
from assignment3.src.visualization.common import plt, display_name


def select_prediction_samples(truth, predicted, n_correct=5, n_incorrect=5):
    if len(truth) != len(predicted) or min(n_correct, n_incorrect) < 0:
        raise ValueError("Prediction vectors and nonnegative selection limits are required")
    return {"correct": [i for i, (a, b) in enumerate(zip(truth, predicted)) if a == b][:n_correct],
            "incorrect": [i for i, (a, b) in enumerate(zip(truth, predicted)) if a != b][:n_incorrect]}


def plot_prediction_samples(run, output):
    predictions, labels = run["predictions"], run["labels"]
    selected = select_prediction_samples(predictions["y_true"], predictions["y_pred"])
    fig = plt.figure(figsize=(20, 10), layout="constrained")
    grid = fig.add_gridspec(2, 5)
    for row, (group, indices) in enumerate(selected.items()):
        for column in range(5):
            cell = grid[row, column].subgridspec(2, 1, height_ratios=(2, 1.2))
            picture, text = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
            picture.axis("off")
            text.axis("off")
            if column >= len(indices):
                continue
            index = indices[column]
            sample = run["rows"][index]
            with Image.open(resolve_path(sample["image_path"])) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((700, 500))
                picture.imshow(image)
            truth, predicted = predictions["y_true"][index], predictions["y_pred"][index]
            text.text(0, 1, f"True: {labels[truth]}\nPred: {labels[predicted]}", va="top", fontsize=10,
                      color="#23744a" if truth == predicted else "#b43b3b")
            text.text(0, 0.6, textwrap.fill(sample["headline"], 35), va="top", fontsize=9)
            picture.set_title(f"{group.capitalize()} | ID {sample['sample_id'][:8]}", fontsize=9)
    fig.suptitle(f"{display_name(run)} - correct examples (top) / incorrect examples (bottom)", fontsize=14)
    fig.supxlabel("First examples in validation manifest order. Images provide sample context; U2 predicts from headlines only.", fontsize=10)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {group: [run["rows"][i]["sample_id"] for i in indices] for group, indices in selected.items()}

def plot_prediction_gallery(group_name, group, labels, output, limit=4, root=None):
    """Render real image/headline cases; correctness does not imply causal support."""
    if not 1 <= limit <= 8:
        raise ValueError("Gallery limit must be between 1 and 8")
    examples = group["examples"][:limit]
    titles = {"text_wrong_fusion_right": "Text wrong, fusion correct",
              "image_wrong_fusion_right": "Image wrong, fusion correct",
              "any_unimodal_right_fusion_wrong": "A unimodal model correct, fusion wrong",
              "all_wrong": "All three models wrong", "all_right": "All three models correct"}
    fig = plt.figure(figsize=(14, max(5, ((len(examples) + 1) // 2) * 6)), layout="constrained")
    if not examples:
        axis = fig.add_subplot()
        axis.axis("off")
        axis.text(0.5, 0.5, "No validation samples in this group.", ha="center", va="center")
    else:
        grid = fig.add_gridspec((len(examples) + 1) // 2, 2)
        for index, example in enumerate(examples):
            cell = grid[index // 2, index % 2].subgridspec(2, 1, height_ratios=(2, 1.1))
            picture, text = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
            path = Path(root) / example["image_path"] if root is not None else resolve_path(example["image_path"])
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((1000, 700))
                picture.imshow(image)
            picture.set_title(f"ID: {example['sample_id']}", fontsize=9)
            picture.axis("off")
            text.axis("off")
            text.text(0, 1, textwrap.fill(example["headline"], 65), va="top", fontsize=10)
            text.text(0, 0.48, f"True topic: {labels[example['truth']]}", fontsize=10, weight="bold")
            for y, caption, key in ((0.31, "U1 Image", "image_prediction"),
                                    (0.16, "U2 Text", "text_prediction"),
                                    (0.01, "Fusion", "fusion_prediction")):
                correct = example[key] == example["truth"]
                text.text(0, y, f"{caption}: {labels[example[key]]} ({'correct' if correct else 'wrong'})",
                          fontsize=10, color="#23744a" if correct else "#b43b3b")
    fig.suptitle(f"{titles[group_name]} | {group['count']} samples ({group['fraction']:.1%} of validation)", fontsize=13)
    fig.supxlabel("Selected examples follow manifest order. Groups may overlap; manually review modality support/conflict.", fontsize=9)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return [example["sample_id"] for example in examples]
