"""Terminal and JSON batch progress, independent of model computation."""

import sys
import time

from assignment3.src.utils.io import write_json


def format_duration(seconds):
    if seconds is None:
        return "--:--"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class BatchProgress:
    def __init__(self, stage, total_batches, epoch=None, epochs=None, path=None,
                 interval=50, stream=None, clock=None):
        self.stage, self.total = stage, total_batches
        self.epoch, self.epochs, self.path = epoch, epochs, path
        self.interval = interval
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock if clock is not None else time.perf_counter
        self.started = self.clock()
        self.tty = self.stream.isatty()
        self.update(0, 0, None)

    def update(self, batches, samples, mean_loss):
        if batches not in (0, 1, self.total) and batches % self.interval:
            return
        elapsed = self.clock() - self.started
        fraction = batches / self.total if self.total else 0
        eta = elapsed / batches * (self.total - batches) if batches else None
        state = {"stage": self.stage, "epoch": self.epoch, "epochs": self.epochs,
                 "batches": batches, "total_batches": self.total, "samples": samples,
                 "mean_loss": mean_loss, "percent": fraction * 100,
                 "elapsed_seconds": elapsed, "eta_seconds": eta}
        if self.path:
            write_json(self.path, state)
        heading = f"Epoch {self.epoch}/{self.epochs}" if self.epochs else f"Epoch {self.epoch}"
        if self.epoch is None:
            heading = "Evaluation"
        filled = min(20, int(fraction * 20))
        bar = "#" * filled + "-" * (20 - filled)
        loss = f"{mean_loss:.4f}" if mean_loss is not None else "--"
        line = (f"{heading} | {self.stage.capitalize()} [{bar}] "
                f"{batches}/{self.total} ({fraction:.1%}) | loss={loss} | "
                f"elapsed={format_duration(elapsed)} ETA={format_duration(eta)}")
        end = "\n" if not self.tty or batches == self.total else "\r"
        print(line.ljust(125) if self.tty else line, file=self.stream, end=end, flush=True)
