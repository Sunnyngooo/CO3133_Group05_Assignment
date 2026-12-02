"""Evaluate online or cached-feature classifiers on an explicitly chosen split."""

import torch

from assignment3.src.metrics.cls_metrics import compute_classification_metrics
from assignment3.src.utils.progress import BatchProgress


def move_batch(batch, device):
    return {key: value.to(device, dtype=torch.float32 if value.is_floating_point() else value.dtype)
            if isinstance(value, torch.Tensor) else value for key,value in batch.items()}


def evaluate(model, data_loader, loss_fn, device, num_classes, progress_path=None,
             epoch=None, epochs=None, show_progress=False):
    model.eval()
    total, running_loss = 0, 0.0
    truth, prediction, ids = [], [], []
    progress = BatchProgress("validation", len(data_loader), epoch, epochs, progress_path) if show_progress else None
    with torch.no_grad():
        for batch_index, batch in enumerate(data_loader, 1):
            batch = move_batch(batch, device)
            logits = model(batch)
            loss = loss_fn(logits, batch["labels"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Evaluation loss is not finite")
            size = batch["labels"].size(0)
            total += size
            running_loss += loss.item()*size
            truth.extend(batch["labels"].cpu().tolist())
            prediction.extend(logits.argmax(dim=1).cpu().tolist())
            ids.extend(batch.get("sample_ids", []))
            if progress:
                progress.update(batch_index, total, running_loss / total)
    if not total:
        raise ValueError("Evaluation loader is empty")
    metrics = compute_classification_metrics(truth, prediction, num_classes)
    metrics["loss"] = running_loss/total
    return metrics, {"sample_ids":ids,"y_true":truth,"y_pred":prediction}
