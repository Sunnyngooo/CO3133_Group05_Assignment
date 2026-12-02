"""Compose cleaning, grouping, fixed manifests, statistics and EDA."""
from collections import Counter
import csv
import json
from pathlib import Path

from assignment3.src.data.grouping import build_groups
from assignment3.src.data.metadata import selection_digest
from assignment3.src.data.split import assign_splits, write_manifests
from assignment3.src.data.statistics import compute_statistics, write_eda_report
from assignment3.src.utils.io import write_json
from assignment3.src.utils.paths import ROOT
from assignment3.src.utils.urls import canonical_url
from assignment3.src.visualization.eda import make_review_gallery, plot_eda


def prepare_run(args):
    source = ROOT / "data/assignment3/processed" / args.run_name
    output = ROOT / "outputs/assignment3" / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    download_summary = json.loads((source / "download_summary.json").read_text(encoding="utf-8"))
    with (source / "image_audit.csv").open(encoding="utf-8", newline="") as stream:
        image_audit = {row["image_id"]: row for row in csv.DictReader(stream)}
    if set(image_audit) != {row["image_id"] for row in selected} or download_summary["selection_sha256"] != selection_digest(selected):
        raise ValueError("Download audit is incomplete or does not match the selection")
    labels = sorted({row["section"] for row in selected})
    label_to_id = {label: index for index, label in enumerate(labels)}
    prepared = []
    exclusions = Counter()
    for row in selected:
        audit = image_audit[row["image_id"]]
        if audit["status"] == "failed":
            exclusions["download_failed"] += 1
            continue
        if not row.get("headline", "").strip():
            exclusions["empty_headline"] += 1
            continue
        if not (ROOT / audit["path"]).is_file():
            raise ValueError(f"Audited image no longer exists: {row['image_id']}")
        prepared.append({
            "sample_id": row["image_id"], "image_id": row["image_id"],
            "image_path": Path(audit["path"]).as_posix(),
            "image_source": audit.get("image_source", "metadata"),
            "headline": row["headline"].strip(), "abstract": row.get("abstract", ""),
            "normalized_headline": " ".join(row["headline"].split()).casefold(),
            "caption": row.get("caption", ""), "label": row["section"], "label_id": label_to_id[row["section"]],
            "image_url": row["image_url"], "article_url": row["article_url"],
            "canonical_image_url": canonical_url(row["image_url"]),
            "canonical_article_url": canonical_url(row["article_url"]),
            "metadata_group": row["metadata_group"],
            "pixel_sha256": audit["pixel_sha256"], "file_sha256": audit["file_sha256"],
            "width": int(audit["width"]), "height": int(audit["height"]), "file_bytes": int(audit["bytes"]),
        })
    if len(prepared) < 5000 or len(labels) < 5:
        raise ValueError("Prepared scope does not meet the default classification threshold")
    missing_classes = set(labels) - {row["label"] for row in prepared}
    if missing_classes:
        raise ValueError(f"No valid pairs remain for selected classes: {sorted(missing_classes)}")
    groups, near_pairs = build_groups(prepared)
    splits = assign_splits(groups, args.seed)
    hashes = write_manifests(source, splits)
    write_json(source / "label_mapping.json", label_to_id)
    write_json(output / "near_duplicate_pairs.json", near_pairs)
    metadata = json.loads((ROOT / "data/assignment3/raw/nytimes_dataset.json").read_text(encoding="utf-8"))
    metadata_counts = dict(Counter(row["section"] for row in metadata))
    plot_eda(output, prepared, metadata_counts, splits)
    review = make_review_gallery(output, prepared, args.review_per_class, args.seed)
    summary = compute_statistics(selected, download_summary, prepared, groups, near_pairs,
                                 splits, hashes, review, metadata, args.seed, exclusions, args.run_name)
    write_json(output / "eda_summary.json", summary)
    write_eda_report(output, summary, download_summary, prepared)
    print(json.dumps({key: summary[key] for key in ["prepared_pairs", "classes", "split_counts", "groups", "near_duplicate_links", "mixed_label_groups", "leakage_checks"]}, indent=2), flush=True)
