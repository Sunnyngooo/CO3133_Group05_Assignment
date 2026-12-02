"""Launch one training/smoke run with streamed logs and native-crash status."""

import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.experiment import make_run_name
from assignment3.src.utils.processes import run_logged_process
from assignment3.src.utils.train_cli import parse_args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.resume_run:
        config = json.loads((resolve_path(args.resume_run) / "config.json").read_text(encoding="utf-8"))
    else:
        config = load_config(args.config)
    name = args.run_name or make_run_name(args.model, config["experiment"]["seed"], args.smoke)
    run_dir = resolve_path("outputs/assignment3/runs") / name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists; choose a new name: {run_dir}")
    logs = resolve_path("outputs/assignment3/launches")
    logs.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "assignment3.scripts.train", *argv]
    if args.run_name is None:
        command.extend(["--run-name", name])
    code = run_logged_process(command, resolve_path("."), logs / f"{name}.log", run_dir)
    if code:
        raise SystemExit(code)
    print(f"Run finished: {name}. No subsequent run launched.", flush=True)


if __name__ == "__main__":
    main()
