"""Image/headline samples from the existing immutable split manifests."""

import json
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset

from assignment3.src.utils.paths import ROOT


def load_label_mapping(path):
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Label mapping must be a nonempty object")
    if any(not isinstance(name, str) or type(value) is not int for name, value in mapping.items()):
        raise ValueError("Label mapping must map names to integer IDs")
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Label IDs must be unique and contiguous starting at zero")
    return mapping


class NewsDataset(Dataset):
    def __init__(self, manifest, label_mapping, transform, root=ROOT, expected_split=None,
                 modalities=("image", "text")):
        self.root = Path(root).resolve()
        self.transform = transform
        self.modalities = tuple(modalities)
        self.label_mapping = load_label_mapping(label_mapping)
        self.samples = []
        seen = set()
        with Path(manifest).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_id = row.get("sample_id") or row.get("image_id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError(f"Missing or repeated sample ID at line {line_number}")
                if not isinstance(row.get("headline"), str) or not row["headline"].strip():
                    raise ValueError(f"Missing headline for {sample_id}")
                if expected_split is not None and row.get("split") != expected_split:
                    raise ValueError(f"Unexpected split for {sample_id}")
                label_id = row.get("label_id")
                if type(label_id) is not int or self.label_mapping.get(row.get("label")) != label_id:
                    raise ValueError(f"Label and label_id disagree for {sample_id}")
                image_path = row.get("image_path")
                if not isinstance(image_path, str) or not image_path:
                    raise ValueError(f"Missing image path for {sample_id}")
                path = (self.root / image_path).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError(f"Image path must stay inside the dataset root: {sample_id}")
                # Pass only model inputs/targets and traceability ID onward.
                # URLs, editorial metadata and label names never enter the tokenizer.
                self.samples.append({"sample_id": sample_id, "headline": row["headline"],
                                     "label": label_id, "image_path": path})
                seen.add(sample_id)
        if not self.samples:
            raise ValueError("Manifest must contain at least one sample")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        result = {"headline": row["headline"], "label": row["label"], "sample_id": row["sample_id"]}
        if "image" in self.modalities:
            try:
                with Image.open(row["image_path"]) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    result["image"] = self.transform(image)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read image for {row['sample_id']}: {row['image_path']}") from error
        return result
