"""Run exactly one explicit A3 stage; check/smoke never continue into training."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.src.metrics.results import load_run_results
from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.experiment import timestamp
from assignment3.src.utils.io import write_json
from assignment3.src.utils.processes import run_logged_process


def checked_summary(run_name, validation):
    result = load_run_results(resolve_path("outputs/assignment3/runs") / run_name)
    if result["predictions"]["sample_ids"] != [row["sample_id"] for row in validation]:
        raise ValueError(f"Validation IDs mismatch: {run_name}")
    if result["predictions"]["y_true"] != [row["label_id"] for row in validation]:
        raise ValueError(f"Validation labels mismatch: {run_name}")
    return {"run_name": run_name, **result["summary"]}


def validate_ablation_recipe(f2, ablation):
    if f2["model"]["name"] != "cross_attention" or ablation["model"]["name"] != "concat":
        raise ValueError("Expected cross_attention F2 and concat remove-attention control")
    def shared(config):
        config = json.loads(json.dumps(config))
        config["model"].pop("name")
        config["model"].pop("attention_heads", None)
        return config
    if shared(f2) != shared(ablation):
        raise ValueError("F2 and ablation must share data, seed, preprocessing, head and training recipe")


def stage_fingerprint(config, ablation):
    digest = hashlib.sha256(json.dumps([config, ablation], sort_keys=True).encode())
    for root in (resolve_path("assignment3/src"), resolve_path("assignment3/scripts")):
        for path in sorted(root.rglob("*.py")):
            digest.update(str(path.relative_to(resolve_path("."))).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def build_stage_command(stage, group, config, ablation_config):
    choices = {"smoke": ("cross_attention", config, "smoke"),
               "train-f2": ("cross_attention", config, "cross_attention"),
               "train-ablation": ("concat", ablation_config, "remove_attention")}
    model, path, suffix = choices[stage]
    name = f"{group}_{suffix}"
    command = [sys.executable, "-u", "-m", "assignment3.scripts.train", "--config", str(path),
               "--model", model, "--run-name", name]
    if stage == "smoke":
        command.append("--smoke")
    return name, command


def require_stage(folder, stage, fingerprint):
    previous = json.loads((folder / "stages" / stage / "status.json").read_text(encoding="utf-8"))
    if previous.get("state") != "complete" or previous.get("fingerprint") != fingerprint:
        raise ValueError(f"Stage {stage} must complete with the current code/config before continuing")
    return previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concat-run", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--stage", choices=("check", "smoke", "train-f2", "train-ablation"), default="check")
    parser.add_argument("--config", default="configs/assignment3-cross-attention.yaml")
    parser.add_argument("--ablation-config", default="configs/assignment3-remove-attention.yaml")
    args = parser.parse_args(argv)
    for name in (args.group, args.concat_run):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Group/run names may contain only letters, digits, underscores or hyphens")
    config, ablation = load_config(args.config), load_config(args.ablation_config)
    validate_ablation_recipe(config, ablation)
    fingerprint = stage_fingerprint(config, ablation)
    folder = resolve_path("outputs/assignment3/baseline_groups") / args.group
    if args.stage != "check":
        require_stage(folder, "check", fingerprint)
    if args.stage in ("train-f2", "train-ablation"):
        smoke = require_stage(folder, "smoke", fingerprint)
        smoke_status = json.loads((resolve_path("outputs/assignment3/runs") / smoke["run_name"] / "status.json").read_text(encoding="utf-8"))
        if smoke_status.get("state") != "smoke_passed":
            raise ValueError("GPU smoke test must pass before training")
    if args.stage == "train-ablation":
        previous = require_stage(folder, "train-f2", fingerprint)
        load_run_results(resolve_path("outputs/assignment3/runs") / previous["run_name"])
    stage_dir = folder / "stages" / args.stage
    stage_dir.mkdir(parents=True, exist_ok=False)
    status = {"state": "running", "stage": args.stage, "fingerprint": fingerprint,
              "started_at": timestamp(), "concat_run": args.concat_run}
    write_json(stage_dir / "status.json", status)
    try:
        if args.stage == "check":
            validation = [json.loads(line) for line in resolve_path(
                config["prepared_data"]["validation_manifest"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            summaries = [checked_summary(name, validation) for name in (
                "online_baselines_20261109_image_only", "online_baselines_20261109_text_only", args.concat_run)]
            write_json(stage_dir / "baseline_validation.json", summaries)
        else:
            name, command = build_stage_command(args.stage, args.group, args.config, args.ablation_config)
            status.update(run_name=name, command=command)
            write_json(stage_dir / "status.json", status)
            code = run_logged_process(command, resolve_path("."), stage_dir / "run.log",
                                      resolve_path("outputs/assignment3/runs") / name)
            if code:
                raise subprocess.CalledProcessError(code, command)
            if args.stage == "smoke":
                saved = json.loads((resolve_path("outputs/assignment3/runs") / name / "status.json").read_text(encoding="utf-8"))
                if saved.get("state") != "smoke_passed":
                    raise ValueError("Smoke process returned without smoke_passed status")
            else:
                result = load_run_results(resolve_path("outputs/assignment3/runs") / name)
                write_json(stage_dir / "validation_summary.json", result["table_row"])
        status.update(state="complete", finished_at=timestamp())
        write_json(stage_dir / "status.json", status)
        print(f"Stage {args.stage} complete. Stopped; no next stage was launched.", flush=True)
    except BaseException as error:
        status.update(state="failed", finished_at=timestamp(), error=f"{type(error).__name__}: {error}")
        write_json(stage_dir / "status.json", status)
        (stage_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
