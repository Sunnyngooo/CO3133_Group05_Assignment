"""Conservative metadata, exact and perceptual duplicate grouping."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

from assignment3.src.utils.paths import ROOT
from assignment3.src.utils.urls import canonical_url


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def metadata_groups(records):
    """Group all metadata before selecting a subset, including transitive links."""
    union = UnionFind(len(records))
    seen = {}
    for index, record in enumerate(records):
        for field in ("article_url", "image_url"):
            url = canonical_url(record.get(field, ""))
            if not url:
                continue
            key = (field, url)
            if key in seen:
                union.union(index, seen[key])
            else:
                seen[key] = index
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        grouped[union.find(index)].append(record)
    groups = []
    for rows in grouped.values():
        group_id = "meta_" + min(row["image_id"] for row in rows)
        groups.append((group_id, rows))
    return sorted(groups, key=lambda item: item[0])


def perceptual_features(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
        code = sum(int(bit) << index for index, bit in enumerate(bits))
        thumb = np.asarray(image.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        return code, thumb, float(gray.std()), image.width / image.height


def perceptual_feature_stream(rows, workers):
    # map yields in input order, so worker completion order cannot change groups.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(perceptual_features, (ROOT / row["image_path"] for row in rows))


def build_groups(rows, workers=4):
    union = UnionFind(len(rows))
    seen = {}
    for index, row in enumerate(rows):
        keys = [
            ("metadata_group", row["metadata_group"]),
            ("pixels", row["pixel_sha256"]),
            ("file", row["file_sha256"]),
            ("headline", row["normalized_headline"]),
            ("image_url", canonical_url(row["image_url"])),
            ("article_url", canonical_url(row["article_url"])),
        ]
        for key in keys:
            if key in seen:
                union.union(index, seen[key])
            else:
                seen[key] = index

    # Conservative similarity groups, not claims that the news event is identical.
    by_hash = defaultdict(list)
    features = []
    near_pairs = []
    for index, (row, feature) in enumerate(zip(rows, perceptual_feature_stream(rows, workers))):
        code, thumbnail, variation, aspect = feature
        if variation >= 10:
            for candidate in [code] + [code ^ (1 << bit) for bit in range(64)]:
                for previous in by_hash[candidate]:
                    _, previous_thumb, previous_variation, previous_aspect = features[previous]
                    if previous_variation < 10 or abs(aspect - previous_aspect) > 0.05:
                        continue
                    rmse = float(np.sqrt(np.mean((thumbnail - previous_thumb) ** 2)))
                    if rmse <= 5:
                        union.union(index, previous)
                        near_pairs.append({
                            "left_id": rows[previous]["image_id"], "right_id": row["image_id"],
                            "dhash_distance": (code ^ features[previous][0]).bit_count(),
                            "thumbnail_rgb_rmse": round(rmse, 4),
                            "same_label": rows[previous]["label"] == row["label"],
                        })
            by_hash[code].append(index)
        features.append(feature)
        if (index + 1) % 1000 == 0:
            print(f"Image similarity audit {index + 1}/{len(rows)}", flush=True)
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[union.find(index)].append(row)
    groups = []
    for members in grouped.values():
        group_id = "group_" + min(row["image_id"] for row in members)
        for row in members:
            row["group_id"] = group_id
        groups.append(members)
    return sorted(groups, key=lambda members: members[0]["group_id"]), near_pairs
