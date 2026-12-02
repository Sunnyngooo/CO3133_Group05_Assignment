"""Verify all cached IDs/labels/hashes and compare sampled encoder outputs."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from assignment3.src.data.feature_cache import CachedFeatureDataset, cache_identity, file_sha256
from assignment3.src.data.loader import build_dataloaders
from assignment3.src.models.encoders import build_encoders
from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/assignment3-training.yaml")
    parser.add_argument("--cache-dir", default="data/assignment3/cache/frozen_features_v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    set_seed(config["experiment"]["seed"], True)
    root = resolve_path(args.cache_dir)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    identity = cache_identity(config)
    assert metadata["status"] == "complete" and metadata["identity"] == identity
    encoders = build_encoders(config, local_files_only=True)
    for encoder in encoders.values():
        encoder.to("cuda")
    loaders = build_dataloaders(config, local_files_only=True)
    report = {"scope": "cache integrity and sampled numerical verification, no training",
              "identity": identity, "splits": {}, "numerical_tolerance": {"atol": 0.002, "rtol": 0.002}}
    for split, loader in loaders.items():
        folder = root / split
        count = len(loader.dataset)
        info = metadata["splits"][split]
        assert info["count"] == count
        ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
        assert ids == [row["sample_id"] for row in loader.dataset.samples]
        for name, expected in info["file_sha256"].items():
            assert file_sha256(folder / name) == expected, (split, name, "hash mismatch")
        for name, shape in info["shapes"].items():
            array = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            try:
                assert list(array.shape) == shape, (split, name, "shape mismatch")
                if name.endswith("features"):
                    assert array.dtype == np.float16
                    for start in range(0, count, 256):
                        assert np.isfinite(array[start:start+256]).all(), (split, name, "nonfinite")
                elif name == "labels":
                    assert array.tolist() == [row["label"] for row in loader.dataset.samples]
                else:
                    assert np.isin(array, [0, 1]).all()
            finally:
                array._mmap.close()
        samples = []
        with CachedFeatureDataset(root, split, expected_identity=identity) as cached:
            for index in sorted({0, count // 2, count - 1}):
                batch = loader.collate_fn([loader.dataset[index]])
                stored = cached[index]
                image = encoders["image"](batch["images"].to("cuda"))[0].cpu()
                text = encoders["text"](batch["input_ids"].to("cuda"),
                                        batch["attention_mask"].to("cuda"))[0].cpu()
                assert stored["sample_ids"] == batch["sample_ids"][0]
                assert torch.equal(stored["attention_mask"], batch["attention_mask"][0])
                assert torch.allclose(stored["image_features"], image, atol=0.002, rtol=0.002)
                assert torch.allclose(stored["text_features"], text, atol=0.002, rtol=0.002)
                samples.append({"sample_id": stored["sample_ids"],
                                "image_max_abs_error": (stored["image_features"]-image).abs().max().item(),
                                "text_max_abs_error": (stored["text_features"]-text).abs().max().item()})
        report["splits"][split] = {"count": count, "all_ids_labels_hashes_finite": "passed",
                                    "encoder_comparisons": samples}
        print(f"Verified {split}: {count} cached pairs", flush=True)
    assert cache_identity(config) == identity
    report["total_pairs"] = sum(item["count"] for item in report["splits"].values())
    report["cache_bytes"] = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"total_pairs": report["total_pairs"], "cache_bytes": report["cache_bytes"]}))


if __name__ == "__main__":
    main()
