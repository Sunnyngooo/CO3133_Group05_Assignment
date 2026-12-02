"""Read metadata and select complete groups deterministically."""
from collections import Counter
import hashlib
from pathlib import Path
import json
import random

from assignment3.src.data.grouping import metadata_groups


def load_records(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError("Expected a JSON list of metadata objects")
    ids = [r.get("image_id") for r in records]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        raise ValueError("N24News image_id values must be present and unique")
    return records


def select_records(records, per_class, seed):
    groups = metadata_groups(records)
    rng = random.Random(seed)
    rng.shuffle(groups)
    counts = Counter()
    selected = []
    for group_id, rows in groups:
        additions = Counter(row["section"] for row in rows)
        if per_class and any(counts[label] + number > per_class for label, number in additions.items()):
            continue
        for row in rows:
            selected.append({**row, "metadata_group": group_id})
        counts.update(additions)
    selected.sort(key=lambda row: row["image_id"])
    return selected


def selection_digest(records):
    return hashlib.sha256("\n".join(sorted(r["image_id"] for r in records)).encode()).hexdigest()
