"""Inspect one real training batch without loading model weights or training."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from assignment3.src.data.loader import build_dataloaders
from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/assignment3-training.yaml")
    parser.add_argument("--offline", action="store_true", help="Use only cached tokenizer files")
    parser.add_argument("--output", type=Path, help="Save this check as a new JSON report")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    set_seed(config["experiment"]["seed"], config["experiment"]["deterministic"])
    loaders = build_dataloaders(config, local_files_only=args.offline)
    batch = next(iter(loaders["train"]))
    prepared = config["prepared_data"]
    # Check image/headline/label alignment against manifest IDs, not batch position.
    samples = {row["sample_id"]: row for row in loaders["train"].dataset.samples}
    for index, sample_id in enumerate(batch["sample_ids"]):
        assert samples[sample_id]["headline"] == batch["headlines"][index]
        assert samples[sample_id]["label"] == batch["labels"][index].item()
    assert tuple(batch["images"].shape[1:]) == (3, 224, 224)
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[1] == config["data"]["max_length"]
    assert batch["labels"].min() >= 0
    assert batch["labels"].max() < len(loaders["train"].dataset.label_mapping)
    assert torch.isfinite(batch["images"]).all()
    assert set(batch["attention_mask"].flatten().tolist()) <= {0, 1}
    cuda_check = "not_available"
    if torch.cuda.is_available():
        images = batch["images"].to("cuda")
        assert torch.isfinite(images.square().mean()).item()
        torch.cuda.synchronize()
        cuda_check = "batch_transfer_and_tensor_operation_passed"
    report = {
        "scope": "input pipeline only; no encoder forward, backward or model training",
        "approval_basis": "user asked to proceed assuming approval; instructor record unchanged",
        "split_counts": {name: len(loader.dataset) for name, loader in loaders.items()},
        "shapes": {key: list(value.shape) for key, value in batch.items() if isinstance(value, torch.Tensor)},
        "sample_ids": batch["sample_ids"], "label_count": len(loaders["train"].dataset.label_mapping),
        "tokenizer": config["model"]["text_encoder"], "tokenizer_revision": config["model"]["text_revision"],
        "split_hashes": {name: hashlib.sha256(resolve_path(prepared[f"{name}_manifest"]).read_bytes()).hexdigest()
                         for name in loaders},
        "cuda": cuda_check, "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
