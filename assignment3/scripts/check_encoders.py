"""Run the two frozen pretrained encoders on one real training batch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Configure before CUDA initialization, only for this process and its children.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from assignment3.src.data.loader import build_dataloaders
from assignment3.src.models.encoders import build_encoders
from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/assignment3-training.yaml")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Small forward-only check; does not change the saved training config")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    config = load_config(args.config)
    config["data"]["batch_size"] = args.batch_size
    set_seed(config["experiment"]["seed"], config["experiment"]["deterministic"])
    encoders = build_encoders(config, args.offline)
    loaders = build_dataloaders(config, local_files_only=args.offline)
    batch = next(iter(loaders["train"]))
    device = torch.device(args.device)
    for encoder in encoders.values():
        encoder.to(device)
        encoder.train()  # Must remain eval through a future parent training loop.
        assert all(not module.training for module in encoder.modules())
    images = encoders["image"](batch["images"].to(device))
    text = encoders["text"](batch["input_ids"].to(device), batch["attention_mask"].to(device))
    assert tuple(images.shape) == (len(batch["sample_ids"]), 49, 512)
    assert tuple(text.shape) == (len(batch["sample_ids"]), config["data"]["max_length"], 768)
    assert torch.isfinite(images).all() and torch.isfinite(text).all()
    assert not images.requires_grad and not text.requires_grad
    assert all(not p.requires_grad for encoder in encoders.values() for p in encoder.parameters())
    if device.type == "cuda":
        torch.cuda.synchronize()
    prepared = config["prepared_data"]
    report = {
        "scope": "real pretrained frozen encoder forward only; no classifier training",
        "image_shape": list(images.shape), "text_shape": list(text.shape),
        "image_weights_sha256": hashlib.sha256(encoders["image"].weight_path.read_bytes()).hexdigest(),
        "text_revision": config["model"]["text_revision"], "attention_implementation": "eager",
        "sample_ids": batch["sample_ids"], "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "encoder_parameters": {name: sum(p.numel() for p in encoder.parameters())
                               for name, encoder in encoders.items()},
        "trainable_encoder_parameters": 0,
        "split_hashes": {name: hashlib.sha256(resolve_path(prepared[f"{name}_manifest"]).read_bytes()).hexdigest()
                         for name in ("train", "validation", "test")},
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
