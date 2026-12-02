"""Reused from Assignment 1; class count is explicit for N24News metrics."""

import torch
from pathlib import Path
import os
import tempfile

def save_checkpoint(path: Path, model, optimizer, epoch, val_metrics, config):
    # Checkpoint path
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path object.")
    path.parent.mkdir(parents=True, exist_ok=True)

    # Checkpoint dict
    checkpoint = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'val_metrics': val_metrics,
        'config': config
    }
    # Replace only after serialization succeeds; preserve an existing good file.
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def load_checkpoint(path: Path, model, device, optimizer=None):
    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path object.")

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint in {path} not found.")

    checkpoint = torch.load(path, map_location=device, weights_only=True) # limit pytorch unpickling

    model.load_state_dict(checkpoint['model_state'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state'])

    return checkpoint
