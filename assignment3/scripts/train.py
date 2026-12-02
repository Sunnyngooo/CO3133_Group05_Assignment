"""Train one full-data baseline with online frozen encoders and validation selection."""

import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import torch

from assignment3.src.data.dataset import load_label_mapping
from assignment3.src.data.loader import build_dataloaders
from assignment3.src.engine.evaluator import move_batch
from assignment3.src.engine.checkpoint import load_checkpoint, save_checkpoint
from assignment3.src.engine.trainer import fit
from assignment3.src.metrics.model_stats import count_parameters
from assignment3.src.models.factory import build_model
from assignment3.src.utils.config import load_config, resolve_path, validate_config
from assignment3.src.utils.experiment import make_run_name, provenance, timestamp, validate_provenance
from assignment3.src.utils.io import write_json
from assignment3.src.utils.seed import set_seed
from assignment3.src.utils.train_cli import parse_args




def main(argv=None):
    args=parse_args(argv)
    parent_dir=resolve_path(args.resume_run) if args.resume_run else None
    config=json.loads((parent_dir/"config.json").read_text(encoding="utf-8")) if parent_dir else load_config(args.config)
    parent_history=None
    if parent_dir:
        validate_provenance(config)
        if config["model"]["name"] != args.model:
            raise ValueError("Resume model must match the parent run")
        parent_history=json.loads((parent_dir/"history.json").read_text(encoding="utf-8"))
        parent_name=config["run_name"]
    config["model"]["name"]=args.model
    if args.epochs is not None:
        config["training"]["epochs"]=args.epochs
    validate_config(config)
    seed=config["experiment"]["seed"]
    set_seed(seed,config["experiment"]["deterministic"])
    name=args.run_name or make_run_name(args.model,seed,args.smoke)
    run_dir=resolve_path("outputs/assignment3/runs")/name
    run_dir.mkdir(parents=True,exist_ok=False)
    status_path=run_dir/"status.json"
    write_json(status_path,{"state":"starting","started_at":timestamp(),"model":args.model})
    try:
        config["run_name"]=name
        if parent_dir:
            config["continuation"]={"parent_run":parent_name,"from_epoch":parent_history["best_epoch"],
                "method":"warm-start from best weights and optimizer; random/shuffle state reset",
                "exact_replay":False,"parent_completed_epochs":len(parent_history["history"]),
                "parent_recorded_seconds":parent_history["training_time"]}
        config["provenance"]=provenance(config,run_dir)
        write_json(run_dir/"config.json",config)
        num_classes=len(load_label_mapping(resolve_path(config["prepared_data"]["label_mapping"])))
        model=build_model(config,num_classes,local_files_only=True).to(args.device)
        modalities=model.classifier.modalities
        loaders=build_dataloaders(config,local_files_only=True,modalities=modalities,
                                  splits=("train","validation"))
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                    lr=config["training"]["lr"],weight_decay=config["training"]["weight_decay"])
        loss_fn=torch.nn.CrossEntropyLoss()
        stats=count_parameters(model)
        assert stats["trainable_params"]>0
        assert all(not p.requires_grad for encoder in model.encoders.values() for p in encoder.parameters())
        print(f"{name}: {len(loaders['train'].dataset)} train / {len(loaders['validation'].dataset)} validation; "
              f"modalities={modalities}; device={args.device}; online encoders",flush=True)
        if args.smoke:
            model.train()
            batch=move_batch(next(iter(loaders["train"])),args.device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(batch)
            loss=loss_fn(logits,batch["labels"])
            assert tuple(logits.shape)==(len(batch["labels"]),num_classes)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is None for encoder in model.encoders.values() for p in encoder.parameters())
            assert all(not module.training for encoder in model.encoders.values() for module in encoder.modules())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.classifier.parameters())
            optimizer.step()
            write_json(run_dir/"smoke.json",{"purpose":"one-batch check; not main training", "loss":loss.item(),
                                            "logits_shape":list(logits.shape),"sample_ids":batch["sample_ids"],
                                            "parameter_counts":stats})
            write_json(status_path,{"state":"smoke_passed","finished_at":timestamp(),"model":args.model})
            print("SMOKE PASSED",flush=True)
            return
        checkpoint=resolve_path("checkpoints/assignment3")/name/"best.pt"
        checkpoint.parent.mkdir(parents=True,exist_ok=False)
        resume_state=None
        if parent_dir:
            parent_checkpoint=resolve_path("checkpoints/assignment3")/parent_name/"best.pt"
            loaded=load_checkpoint(parent_checkpoint,model,args.device,optimizer)
            if loaded["epoch"] != parent_history["best_epoch"]:
                raise ValueError("Parent checkpoint epoch disagrees with parent history")
            prefix=[row for row in parent_history["history"] if row["epoch"]<=loaded["epoch"]]
            if not prefix or loaded["epoch"]>=config["training"]["epochs"]:
                raise ValueError("No remaining epoch budget after parent checkpoint")
            resume_state={"history":prefix,"best_metrics":loaded["val_metrics"],
                          "best_epoch":loaded["epoch"],"stale":0}
            save_checkpoint(checkpoint,model,optimizer,loaded["epoch"],loaded["val_metrics"],config)
            predictions=json.loads((parent_dir/"best_validation_predictions.json").read_text(encoding="utf-8"))
            if predictions["epoch"] != loaded["epoch"]:
                raise ValueError("Parent predictions disagree with checkpoint epoch")
            write_json(run_dir/"best_validation_predictions.json",predictions)
            print(f"Warm-starting after epoch {loaded['epoch']}; previous run retained; RNG reset, not exact replay",flush=True)
        write_json(status_path,{"state":"running","started_at":timestamp(),"model":args.model})
        if args.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        settings=config["training"]
        result=fit(model,loaders["train"],loaders["validation"],loss_fn,optimizer,args.device,num_classes,
                   settings["epochs"],settings["patience"],checkpoint,config,
                   history_path=run_dir/"history.json",progress_path=run_dir/"progress.json",
                   validation_predictions_path=run_dir/"best_validation_predictions.json",
                   resume_state=resume_state,last_checkpoint_path=checkpoint.with_name("last.pt"))
        validate_provenance(config)
        selected=result["history"][result["best_epoch"]-1]
        summary={"model":args.model,"scope":"full-data training; validation selection; test not evaluated",
                 "best_epoch":result["best_epoch"],"validation":selected["val_metrics"],
                 "epochs_completed":len(result["history"]),"training_and_validation_seconds":result["training_time"],
                 "parameter_counts":stats,"checkpoint":str(checkpoint.relative_to(resolve_path('.'))),
                 "peak_cuda_memory_allocated":torch.cuda.max_memory_allocated() if args.device=="cuda" else None}
        write_json(run_dir/"summary.json",summary)
        write_json(status_path,{"state":"complete","finished_at":timestamp(),"model":args.model,**summary})
        print(json.dumps(summary,indent=2),flush=True)
    except BaseException as error:
        write_json(status_path,{"state":"failed","finished_at":timestamp(),"model":args.model,
                                "error":f"{type(error).__name__}: {error}"})
        (run_dir/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    main()
