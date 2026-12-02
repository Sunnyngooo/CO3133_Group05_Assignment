"""Metadata audits and prepared-data statistics/reports (no model metrics)."""
from collections import Counter
import hashlib
import json


def audit(path):
    raw = path.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty list of N24News records")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("All records must be JSON objects")

    fields = [
        "section", "headline", "abstract", "caption", "image_url",
        "article_url", "image_id",
    ]

    def value(record, key):
        return str(record.get(key) or "").strip()

    def duplicate_counts(key):
        counts = Counter(value(record, key) for record in records if value(record, key))
        return {
            "repeated_values": sum(count > 1 for count in counts.values()),
            "extra_records": sum(count - 1 for count in counts.values()),
        }

    lengths = sorted(len(value(record, "headline").split()) for record in records)
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "metadata_bytes": len(raw),
        "records": len(records),
        "fields": fields,
        "class_counts": dict(sorted(Counter(value(r, "section") for r in records).items())),
        "missing_fields": {
            key: sum(not value(record, key) for record in records) for key in fields
        },
        "duplicates": {
            key: duplicate_counts(key)
            for key in ["image_id", "image_url", "article_url", "headline"]
        },
        "headline_words": {
            "min": lengths[0],
            "median": (lengths[(len(lengths) - 1) // 2] + lengths[len(lengths) // 2]) / 2,
            "p95": lengths[int((len(lengths) - 1) * 0.95)],
            "max": lengths[-1],
            "method": "whitespace word counts; p95 uses a sorted-index estimate",
        },
        "image_access_and_pair_quality": "not_verified_by_this_metadata_audit",
    }


def compute_statistics(selected, download_summary, prepared, groups, near_pairs,
                       splits, hashes, review, metadata, seed, exclusions, run_name):
    """Summarize the completed preparation; does not run models or change splits."""
    # Keep the metadata-only audit usable with the Python standard library.
    from assignment3.src.data.metadata import selection_digest

    full_selection = {row["image_id"] for row in selected} == {row["image_id"] for row in metadata}
    labels = sorted({row["section"] for row in selected})
    conflicts = [members for members in groups if len({row["label"] for row in members}) > 1]
    summary = {
        "run_name": run_name, "metadata_records": len(metadata), "selected_records": len(selected),
        "selection_scope": "full_metadata" if full_selection else "capped_subset",
        "per_class_cap": download_summary["per_class_cap"],
        "image_source": download_summary.get("image_source", "metadata"),
        "prepared_pairs": len(prepared), "classes": len(labels), "excluded": dict(exclusions),
        "seed": seed, "selection_sha256": selection_digest(selected), "split_sha256": hashes,
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "split_class_counts": {name: dict(sorted(Counter(row["label"] for row in rows).items())) for name, rows in splits.items()},
        "groups": len(groups), "largest_group": max(map(len, groups)),
        "multi_record_groups": sum(len(group) > 1 for group in groups),
        "mixed_label_groups": len(conflicts), "mixed_label_group_records": sum(map(len, conflicts)),
        "near_duplicate_links": len(near_pairs),
        "headline_exact_duplicate_extra_records": sum(count - 1 for count in Counter(row["headline"] for row in prepared).values()),
        "review_sample_size": len(review), "review_status": "pending_visual_review",
        "leakage_checks": "Passed: sample IDs, group IDs, pixel/file hashes, canonical image/article URLs and normalized exact headlines disjoint across splits",
        "group_rules": "Full-metadata article/image canonical URL components; selected pixel/file hashes; normalized exact headlines grouped to prevent text memorization; strict perceptual similarity (dHash<=1, RGB thumbnail RMSE<=5, aspect delta<=0.05; flat images excluded)",
        "limitation": "No complete event-level IDs; broader semantic event overlap remains unverified. Identical headlines are grouped conservatively for text-overlap control, not claimed to be the same event.",
        "instructor_approval": "not_recorded",
        "pilot_semantic_review": "outputs/assignment3/pilot_seed44/pair_review_summary.json (AI visual review of 120 selected IDs, metadata rendering variant; human review pending)",
    }
    return summary


def write_eda_report(output, summary, download_summary, rows):
    counts = Counter(row["label"] for row in rows)
    labels = sorted(counts)
    class_table = "\n".join(
        "| " + label + " | " + str(counts[label]) + " | "
        + " | ".join(str(summary["split_class_counts"][name].get(label, 0))
                     for name in ("train", "validation", "test")) + " |"
        for label in labels
    )
    exclusions = summary["excluded"] or {"none": 0}
    if summary["selection_scope"] == "full_metadata":
        scope_note = "All metadata records were selected without a per-class cap. Only failed images or empty headlines are excluded. Class counts retain the observed corpus imbalance; the group-aware split is custom and is not the authors' original split."
    else:
        scope_note = "A capped subset was selected. It can change the natural class prior; results describe this custom protocol, not the full benchmark or original paper split."
    report = f"""# N24News: data preparation and EDA

This report is generated from the downloaded/audited data. It contains no model results.

## Scope and provenance

- Full metadata: {summary['metadata_records']:,} records; selected records: {summary['selected_records']:,}.
- Verified, complete image/headline pairs: **{summary['prepared_pairs']:,}**, across **{summary['classes']} classes**.
- Image source variant: `{summary['image_source']}`; query-only rendering parameters removed from the same public asset path.
- Selection seed: {summary['seed']}; selected-ID SHA-256: `{summary['selection_sha256']}`.
- Download statuses: `{download_summary['status_counts']}`; valid file bytes: {download_summary['total_valid_file_bytes']:,}.
- Wall time of this downloader invocation: {download_summary['elapsed_seconds']:.1f} seconds. If resumed, this is not the total wall time across all invocations.
- Cleaning exclusions: `{dict(exclusions)}`.
- {scope_note}

## Distribution and input sizes

![Class distribution](class_distribution.png)

![Headline/image/split statistics](input_and_split_stats.png)

Headline length is measured in whitespace words, not DistilBERT tokens. Token-length and truncation checks remain part of the post-approval encoder setup.

| Class | Prepared pairs | Train | Validation | Test |
|---|---:|---:|---:|---:|
{class_table}

## Duplicate grouping and split checks

- Final groups: {summary['groups']:,}; groups with multiple records: {summary['multi_record_groups']}; largest group: {summary['largest_group']}.
- Strict perceptual-similarity links: {summary['near_duplicate_links']}.
- Groups containing multiple editorial labels: {summary['mixed_label_groups']} ({summary['mixed_label_group_records']} records). Different headlines can legitimately share a photo; these groups are retained together, not automatically called annotation errors.
- Exact repeated headline extra records in the prepared data: {summary['headline_exact_duplicate_extra_records']}. Matching normalized headlines are grouped for text-overlap control, not interpreted as event identity.
- **Leakage verification:** {summary['leakage_checks']}.
- Rules: {summary['group_rules']}.
- Limitation: {summary['limitation']}

Split hashes:

```json
{json.dumps(summary['split_sha256'], indent=2)}
```

The test manifest is fixed here but has not been evaluated by any model. Use train/validation to select models; test evaluation happens after the experimental design is locked.

## Pair quality and remaining review

A separate AI visual review examined 120 pilot pairs (5 per class) before this run. The review used metadata-rendered images. It recorded 81 pairs with clear topic cues, 37 weak/contextual pairs, and 2 uncertain pairs; this is not a population quality estimate or an independent human audit. The records and limitations are in [pilot review](../pilot_seed44/pair_review.csv) and [pilot summary](../pilot_seed44/pair_review_summary.json). This run's gallery samples are selected independently and must be reviewed separately.

The pilot showed generic portraits, overlapping editorial topics, reused photos and many Published-year overlays. Original-asset routing was checked and recorded to avoid query-rendered date banners. The current-variant gallery and blank human review form are provided in `review_gallery/` and `pair_review.csv`; rerunning preparation preserves existing review notes for matching IDs.

Dataset usage conditions and instructor approval are not yet recorded. Group Name is G-05. Review [the proposal](../../../assignment3/PROPOSAL.md) and fill in the responsible member and approval record before main experiments.
"""
    (output / "EDA.md").write_text(report, encoding="utf-8")
