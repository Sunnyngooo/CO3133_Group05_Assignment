"""Training loop adapted from Assignment 1 for multimodal batch dictionaries."""

from pathlib import Path
import time

import torch

from assignment3.src.engine.checkpoint import save_checkpoint
from assignment3.src.engine.evaluator import evaluate, move_batch
from assignment3.src.metrics.cls_metrics import compute_classification_metrics
from assignment3.src.utils.io import write_json
from assignment3.src.utils.progress import BatchProgress


def train_one_epoch(model, train_loader, loss_fn, optimizer, device, num_classes,
                    progress_path=None, epoch=None, epochs=None):
    model.train()
    total, running_loss = 0, 0.0
    truth, prediction = [], []
    progress = BatchProgress("train", len(train_loader), epoch, epochs, progress_path)
    for batch_index, batch in enumerate(train_loader, 1):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = loss_fn(logits, batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is not finite")
        loss.backward()
        optimizer.step()
        size = batch["labels"].size(0)
        total += size
        running_loss += loss.item()*size
        truth.extend(batch["labels"].detach().cpu().tolist())
        prediction.extend(logits.detach().argmax(dim=1).cpu().tolist())
        progress.update(batch_index, total, running_loss / total)
    if not total:
        raise ValueError("Training loader is empty")
    metrics = compute_classification_metrics(truth, prediction, num_classes)
    metrics["loss"] = running_loss/total
    return metrics


def is_better(candidate, best):
    return best is None or (candidate["macro_f1"], -candidate["loss"]) > (best["macro_f1"], -best["loss"])


def fit(model, train_loader, val_loader, loss_fn, optimizer, device, num_classes,
        epochs, patience, checkpoint_path, config, history_path=None, progress_path=None,
        validation_predictions_path=None, resume_state=None, last_checkpoint_path=None):
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    history, best, best_epoch, stale = [], None, None, 0
    if resume_state:
        history = list(resume_state["history"])
        best = dict(resume_state["best_metrics"])
        best_epoch = resume_state["best_epoch"]
        stale = resume_state.get("stale", 0)
    first_epoch = history[-1]["epoch"] + 1 if history else 1
    started = time.perf_counter()
    result = {}
    for epoch in range(first_epoch, epochs+1):
        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, device, num_classes,
                                         progress_path, epoch, epochs=epochs)
        val_metrics, val_predictions = evaluate(model, val_loader, loss_fn, device, num_classes,
                                               progress_path=progress_path, epoch=epoch,
                                               epochs=epochs, show_progress=True)
        history.append({"epoch":epoch,"train_metrics":train_metrics,"val_metrics":val_metrics})
        if is_better(val_metrics, best):
            best, best_epoch, stale = dict(val_metrics), epoch, 0
            save_checkpoint(Path(checkpoint_path), model, optimizer, epoch, val_metrics, config)
            if validation_predictions_path:
                write_json(validation_predictions_path, {"epoch":epoch, "metrics":val_metrics,
                                                          **val_predictions})
        else:
            stale += 1
        if last_checkpoint_path:
            save_checkpoint(Path(last_checkpoint_path), model, optimizer, epoch, val_metrics, config)
        result = {"history":history,"best_epoch":best_epoch,"best_macro_f1":best["macro_f1"],
                  "best_checkpoint_path":str(checkpoint_path),
                  "training_time":time.perf_counter()-started,
                  "checkpoint_selection":"validation macro_f1 max, then validation loss min"}
        if history_path:
            write_json(history_path, result)
        print(f"Epoch {epoch}/{epochs}: train loss={train_metrics['loss']:.4f}, "
              f"val loss={val_metrics['loss']:.4f}, val macro-F1={val_metrics['macro_f1']:.4f}, "
              f"best epoch={best_epoch} (macro-F1={best['macro_f1']:.4f}), "
              f"patience={stale}/{patience}", flush=True)
        if stale >= patience:
            print(f"Early stopping: no improvement for {patience} epochs. "
                  f"Selected checkpoint: epoch {best_epoch}.", flush=True)
            break
    print(f"Training finished. Best epoch={best_epoch}; checkpoint={checkpoint_path}", flush=True)
    return result
