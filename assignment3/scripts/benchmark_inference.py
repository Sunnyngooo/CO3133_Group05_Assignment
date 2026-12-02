"""Benchmark a saved A3 checkpoint on full validation batches."""

import argparse
import json
import os
from itertools import islice
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from assignment3.src.data.dataset import load_label_mapping
from assignment3.src.data.loader import build_dataloaders
from assignment3.src.engine.checkpoint import load_checkpoint
from assignment3.src.engine.evaluator import move_batch
from assignment3.src.models.factory import build_model
from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.experiment import validate_provenance
from assignment3.src.utils.seed import set_seed


def timing_summary(times, batch_size):
    return {
        "median_batch_ms": float(np.median(times)) * 1000,
        "p95_batch_ms": float(np.percentile(times, 95)) * 1000,
        "samples_per_second": len(times) * batch_size / sum(times),
    }


@torch.inference_mode()
def measure(model, loader, warmup, count):
    batch_size = loader.batch_size
    if warmup + count > len(loader.dataset) // batch_size:
        raise ValueError("Warm-up and measurement require more full batches than are available")

    batches = iter(loader)
    for raw in islice(batches, warmup):
        batch = move_batch(raw, "cuda")
        model(batch).argmax(dim=1).cpu()
    torch.cuda.synchronize()

    model_times = []
    pipeline_times = []
    for _ in range(count):
        start = perf_counter()
        batch = move_batch(next(batches), "cuda")
        torch.cuda.synchronize()
        forward_start = perf_counter()
        predictions = model(batch)
        torch.cuda.synchronize()
        forward_end = perf_counter()
        predictions.argmax(dim=1).cpu()
        model_times.append(forward_end - forward_start)
        pipeline_times.append(perf_counter() - start)
    return {
        "model_forward_only": timing_summary(model_times, batch_size),
        "end_to_end_predictions": timing_summary(pipeline_times, batch_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--batches", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 1 or args.batches < 1:
        parser.error("--warmup and --batches must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the A3 benchmark")

    run_dir = resolve_path(args.run_dir)
    output = run_dir / "inference_benchmark.json"
    if output.exists():
        raise FileExistsError(f"Benchmark already exists: {output}")

    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("Benchmark requires a completed training run")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    validate_provenance(config)
    experiment = config["experiment"]
    set_seed(experiment["seed"], experiment["deterministic"])

    mapping = load_label_mapping(resolve_path(config["prepared_data"]["label_mapping"]))
    model = build_model(config, len(mapping), local_files_only=True).to("cuda").eval()
    checkpoint = resolve_path("checkpoints/assignment3") / config["run_name"] / "best.pt"
    saved = load_checkpoint(checkpoint, model, "cpu")
    if saved["epoch"] != summary["best_epoch"] or saved["config"]["run_name"] != config["run_name"]:
        raise ValueError("Checkpoint epoch/run does not match the selected run artifacts")
    del saved

    loader = build_dataloaders(
        config, local_files_only=True, modalities=model.classifier.modalities,
        splits=("validation",),
    )["validation"]
    print(f"Benchmarking {config['run_name']} on CUDA...", flush=True)
    result = {
        "run_name": config["run_name"],
        "epoch": summary["best_epoch"],
        "split": "validation",
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "batch_size": loader.batch_size,
        "warmup_batches": args.warmup,
        "measured_batches": args.batches,
        **measure(model, loader, args.warmup, args.batches),
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
