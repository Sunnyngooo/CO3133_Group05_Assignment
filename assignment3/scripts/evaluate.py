"""Evaluate a baseline checkpoint; validation is the default development split."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from assignment3.src.data.dataset import load_label_mapping
from assignment3.src.data.loader import build_dataloaders
from assignment3.src.engine.checkpoint import load_checkpoint
from assignment3.src.engine.evaluator import evaluate
from assignment3.src.metrics.cls_metrics import compute_per_class_metrics, compute_confusion_matrix
from assignment3.src.models.factory import build_model
from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.experiment import validate_provenance
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",required=True)
    parser.add_argument("--split",choices=("validation","test"),default="validation",
                        help="Use test only after locking the experimental design")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args(argv)
    run_dir=resolve_path(args.run_dir)
    status=json.loads((run_dir/"status.json").read_text(encoding="utf-8"))
    if status.get("state") != "complete":
        raise ValueError("Evaluate a completed run, not an active or interrupted training run")
    output=run_dir/f"evaluation_{args.split}.json"
    if output.exists():
        raise FileExistsError(f"Evaluation already exists; refusing to overwrite: {output}")
    summary=json.loads((run_dir/"summary.json").read_text(encoding="utf-8"))
    config=json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    validate_provenance(config)
    set_seed(config["experiment"]["seed"],config["experiment"]["deterministic"])
    mapping=load_label_mapping(resolve_path(config["prepared_data"]["label_mapping"]))
    model=build_model(config,len(mapping),local_files_only=True).to(args.device)
    checkpoint=resolve_path("checkpoints/assignment3")/config["run_name"]/"best.pt"
    saved=load_checkpoint(checkpoint,model,args.device)
    if saved["epoch"] != summary["best_epoch"] or saved["config"]["run_name"] != config["run_name"]:
        raise ValueError("Checkpoint epoch/run does not match the selected run artifacts")
    loader=build_dataloaders(config,local_files_only=True,modalities=model.classifier.modalities,
                              splits=(args.split,))[args.split]
    metrics,predictions=evaluate(model,loader,torch.nn.CrossEntropyLoss(),args.device,len(mapping))
    result={"split":args.split,"epoch":saved["epoch"],"metrics":metrics,**predictions,
            "per_class":compute_per_class_metrics(predictions["y_true"],predictions["y_pred"],len(mapping)),
            "confusion_matrix":compute_confusion_matrix(predictions["y_true"],predictions["y_pred"],len(mapping)).tolist()}
    with output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({"split":args.split,"metrics":metrics},indent=2))


if __name__=="__main__":
    main()
