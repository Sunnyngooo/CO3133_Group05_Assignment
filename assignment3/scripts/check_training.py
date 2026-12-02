"""Profile frozen features and overfit a fixed small training-only batch."""

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from assignment3.src.data.loader import build_dataloaders
from assignment3.src.models.encoders import build_encoders
from assignment3.src.models.factory import build_classifier
from assignment3.src.utils.config import load_config
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/assignment3-training.yaml")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=300)
    args=parser.parse_args(argv)
    config=load_config(args.config)
    set_seed(config["experiment"]["seed"],True)
    device=torch.device("cuda")
    encoders=build_encoders(config,local_files_only=True)
    for encoder in encoders.values():
        encoder.to(device)
    loader=build_dataloaders(config,local_files_only=True)["train"]
    image_chunks,text_chunks,masks,labels,ids=[],[],[],[],[]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started=time.perf_counter()
    for index,batch in enumerate(loader):
        image_chunks.append(encoders["image"](batch["images"].to(device)).cpu())
        text_chunks.append(encoders["text"](batch["input_ids"].to(device),batch["attention_mask"].to(device)).cpu())
        masks.append(batch["attention_mask"])
        labels.append(batch["labels"])
        ids.extend(batch["sample_ids"])
        if len(ids)>=128:
            break
    torch.cuda.synchronize()
    extraction_seconds=time.perf_counter()-started
    peak=torch.cuda.max_memory_allocated()
    features={"image_features":torch.cat(image_chunks)[:64].half().float().to(device),
              "text_features":torch.cat(text_chunks)[:64].half().float().to(device),
              "attention_mask":torch.cat(masks)[:64].to(device)}
    target=torch.cat(labels)[:64].to(device)
    results={}
    for name in ("image_only","text_only","concat"):
        set_seed(44,True)
        model_config=copy.deepcopy(config)
        model_config["model"]["name"]=name
        model=build_classifier(model_config,len(loader.dataset.label_mapping)).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=0)
        loss_fn=torch.nn.CrossEntropyLoss()
        begun=time.perf_counter()
        for step in range(1,args.steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(features),target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in overfit check: {name}")
            loss.backward()
            optimizer.step()
            if step%10==0 or step==args.steps:
                model.eval()
                with torch.no_grad():
                    logits=model(features)
                    accuracy=(logits.argmax(dim=1)==target).float().mean().item()
                if accuracy>=0.98:
                    break
        torch.cuda.synchronize()
        results[name]={"samples":len(target),"steps":step,"accuracy":accuracy,
                       "last_training_loss":loss.item(),"seconds":time.perf_counter()-begun,
                       "purpose":"training-only sanity check, not benchmark accuracy"}
        print(name,results[name],flush=True)
        if accuracy<0.98:
            raise RuntimeError(f"Overfit sanity threshold not reached for {name}: {accuracy:.4f}")
    assert all(p.grad is None for encoder in encoders.values() for p in encoder.parameters())
    cache_bytes_per_sample=(49*512+config["data"]["max_length"]*768)*2+config["data"]["max_length"]
    report={"scope":"train-only overfit/profile; no validation or test model selection",
            "feature_samples":len(ids),"feature_seconds":extraction_seconds,
            "peak_extraction_vram_bytes":peak,"overfit_sample_ids":ids[:64],
            "float16_cache_bytes_estimate":cache_bytes_per_sample*61218,
            "overfit":results,"encoder_gradients":False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
