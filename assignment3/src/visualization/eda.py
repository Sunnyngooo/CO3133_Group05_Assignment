"""EDA plots and image/headline review contact sheets."""
from collections import Counter, defaultdict
import csv
import random
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from assignment3.src.utils.paths import ROOT


def plot_eda(output, rows, metadata_counts, splits):
    labels = sorted(metadata_counts)
    selected_counts = Counter(row["label"] for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), constrained_layout=True)
    positions = np.arange(len(labels))
    for axis, values, title in [
        (axes[0], metadata_counts, "Full metadata (before image verification)"),
        (axes[1], selected_counts, "Prepared pairs (verified image files)"),
    ]:
        axis.barh(positions, [values[label] for label in labels], color="#3175a8")
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel("Records")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
    fig.savefig(output / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    lengths = [len(row["headline"].split()) for row in rows]
    axes[0].hist(lengths, bins=range(min(lengths), max(lengths) + 2), color="#3175a8")
    axes[0].set(xlabel="Headline whitespace words", ylabel="Records", title="Headline length")
    axes[1].scatter([r["width"] for r in rows], [r["height"] for r in rows], s=3, alpha=0.15)
    axes[1].set(xlabel="Width (pixels)", ylabel="Height (pixels)", title="Image dimensions")
    names = list(splits)
    axes[2].bar(names, [len(splits[name]) for name in names], color=["#3175a8", "#e7a23b", "#4b9d72"])
    axes[2].set(ylabel="Records", title="Group-aware split sizes")
    fig.savefig(output / "input_and_split_stats.png", dpi=150)
    plt.close(fig)


def make_review_gallery(output, rows, per_class, seed):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)
    chosen = []
    for label in sorted(by_class):
        candidates = sorted(by_class[label], key=lambda row: row["image_id"])
        chosen.extend(rng.sample(candidates, min(per_class, len(candidates))))
    review_path = output / "pair_review.csv"
    previous_review = {}
    if review_path.exists():
        with review_path.open(encoding="utf-8", newline="") as stream:
            previous_review = {row["image_id"]: row for row in csv.DictReader(stream)}
    with review_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "label", "headline", "image_path", "relation", "reviewer", "notes"])
        writer.writeheader()
        for row in chosen:
            value = {key: row[key] for key in ("image_id", "label", "headline", "image_path")}
            value.update({key: previous_review.get(row["image_id"], {}).get(key, "")
                          for key in ("relation", "reviewer", "notes")})
            writer.writerow(value)
    gallery = output / "review_gallery"
    gallery.mkdir(exist_ok=True)
    for start in range(0, len(chosen), 8):
        fig, axes = plt.subplots(4, 2, figsize=(14, 14), constrained_layout=True)
        for offset, axis in enumerate(axes.flat):
            index = start + offset
            axis.axis("off")
            if index >= len(chosen):
                continue
            row = chosen[index]
            with Image.open(ROOT / row["image_path"]) as image:
                axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            heading = f"{index + 1}. {row['label']} | {row['image_id'][:8]}"
            axis.set_title(heading + "\n" + textwrap.fill(row["headline"], 65), fontsize=10)
        fig.savefig(gallery / f"pairs_{start // 8 + 1:02d}.jpg", dpi=110)
        plt.close(fig)
    return chosen
