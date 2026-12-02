"""Group-aware split assignment, leakage validation and manifest writing."""
from collections import Counter
import hashlib
import json
import random


def assign_splits(groups, seed, ratios=(0.8, 0.1, 0.1)):
    """Greedily minimize per-class deviation while keeping each whole group intact."""
    rng = random.Random(seed)
    groups = list(groups)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    totals = Counter(row["label"] for group in groups for row in group)
    names = ("train", "validation", "test")
    assigned = {name: Counter() for name in names}
    output = {name: [] for name in names}
    for members in groups:
        addition = Counter(row["label"] for row in members)
        costs = []
        for name, ratio in zip(names, ratios):
            cost = sum(
                ((assigned[name][label] + number - totals[label] * ratio) ** 2
                 - (assigned[name][label] - totals[label] * ratio) ** 2)
                / max(totals[label] * ratio, 1)
                for label, number in addition.items()
            )
            costs.append(cost)
        target = names[min(range(3), key=lambda index: (costs[index], index))]
        assigned[target].update(addition)
        for row in members:
            row["split"] = target
            output[target].append(row)
    for rows in output.values():
        rows.sort(key=lambda row: row["image_id"])
    validate_splits(output, set(totals))
    return output


def validate_splits(splits, labels):
    seen_ids = set()
    seen_groups = set()
    seen_keys = {field: set() for field in ("pixel_sha256", "file_sha256", "canonical_image_url", "canonical_article_url", "normalized_headline")}
    for name, rows in splits.items():
        ids = [row["image_id"] for row in rows]
        if len(ids) != len(set(ids)) or seen_ids.intersection(ids):
            raise ValueError(f"Sample overlap in {name}")
        groups = {row["group_id"] for row in rows}
        if seen_groups.intersection(groups):
            raise ValueError(f"Group overlap in {name}")
        if {row["label"] for row in rows} != labels:
            raise ValueError(f"Some classes are absent from {name}")
        for field, previous in seen_keys.items():
            values = {row[field] for row in rows}
            if previous.intersection(values):
                raise ValueError(f"{field} overlap in {name}")
            previous.update(values)
        seen_ids.update(ids)
        seen_groups.update(groups)


def write_manifests(directory, splits):
    hashes = {}
    for name, rows in splits.items():
        path = directory / (name + ".jsonl")
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        encoded = content.encode("utf-8")
        path.write_bytes(encoded)
        hashes[name] = hashlib.sha256(encoded).hexdigest()
    return hashes
