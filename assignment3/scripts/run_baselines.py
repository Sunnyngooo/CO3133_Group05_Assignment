"""Run baselines sequentially, stopping at the first nonzero child exit code."""

import argparse
import json
from pathlib import Path
import sys
import re

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.experiment import timestamp
from assignment3.src.utils.io import write_json
from assignment3.src.utils.processes import run_logged_process


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/assignment3-training.yaml")
    parser.add_argument("--group",required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.group):
        parser.error("group must contain only letters, digits, underscores or hyphens")
    folder=resolve_path("outputs/assignment3/baseline_groups")/args.group
    folder.mkdir(parents=True,exist_ok=False)
    state={"state":"running","started_at":timestamp(),"smoke":args.smoke,"runs":[]}
    write_json(folder/"status.json",state)
    for name in ("image_only","text_only","concat"):
        run_name=f"{args.group}_{name}"
        command=[sys.executable,"-u","-m","assignment3.scripts.train","--config",args.config,
                 "--model",name,"--run-name",run_name]
        if args.smoke:
            command.append("--smoke")
        state.update(current_model=name,current_run=run_name)
        write_json(folder/"status.json",state)
        try:
            code=run_logged_process(command, resolve_path('.'), folder/f"{name}.log",
                                    resolve_path("outputs/assignment3/runs")/run_name, prefix=f"[{name}] ")
        except BaseException as error:
            state.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         finished_at=timestamp(), error=f"{type(error).__name__}: {error}")
            write_json(folder/"status.json",state)
            raise
        state["runs"].append({"model":name,"run_name":run_name,"exit_code":code})
        if code!=0:
            state.update(state="failed",finished_at=timestamp(),message="Stopped; no subsequent baseline launched")
            write_json(folder/"status.json",state)
            raise SystemExit(code)
    state.update(state="complete",finished_at=timestamp())
    write_json(folder/"status.json",state)
    print(json.dumps(state,indent=2),flush=True)


if __name__=="__main__":
    main()
