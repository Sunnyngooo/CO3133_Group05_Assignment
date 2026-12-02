"""Shared streamed child execution and accurate status on native process failure."""

import json
from pathlib import Path
import subprocess

from assignment3.src.utils.experiment import timestamp
from assignment3.src.utils.io import write_json


def record_process_failure(run_dir, code, interrupted=False):
    path = Path(run_dir) / "status.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if state.get("state") in ("complete", "smoke_passed"):
        return
    state.update(state="interrupted" if interrupted else "failed", finished_at=timestamp(),
                 exit_code=code)
    state.setdefault("error", f"Child process exited with code {code} (0x{code & 0xffffffff:08X})")
    write_json(path, state)


def run_logged_process(command, cwd, log_path, run_dir, prefix=""):
    """Stream to the terminal and log; never restart or launch another process."""
    with Path(log_path).open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(prefix + line, end="", flush=True)
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                record_process_failure(run_dir, process.returncode or -1, interrupted=True)
                raise
    if code:
        record_process_failure(run_dir, code)
    return code
