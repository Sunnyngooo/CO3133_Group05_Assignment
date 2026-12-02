"""Extract all frozen spatial/token features without changing prepared splits."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from assignment3.src.data.feature_cache import cache_identity, file_sha256
from assignment3.src.data.loader import build_dataloaders
from assignment3.src.models.encoders import build_encoders
from assignment3.src.utils.config import load_config, resolve_path
from assignment3.src.utils.io import write_json
from assignment3.src.utils.seed import set_seed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/assignment3-training.yaml")
    parser.add_argument("--cache-dir",default="data/assignment3/cache/frozen_features_v1")
    args=parser.parse_args(argv)
    config=load_config(args.config)
    set_seed(config["experiment"]["seed"],True)
    folder=resolve_path(args.cache_dir)
    folder.mkdir(parents=True,exist_ok=False)
    identity=cache_identity(config)
    metadata={"status":"extracting","identity":identity,"splits":{},
              "quantization":"encoder float32 outputs stored float16; heads read float32",
              "test_usage":"feature extraction only; no test model selection"}
    write_json(folder/"metadata.json",metadata)
    encoders=build_encoders(config,local_files_only=True)
    for encoder in encoders.values():
        encoder.to("cuda")
    loaders=build_dataloaders(config,local_files_only=True)
    started=time.perf_counter()
    for name,original in loaders.items():
        # Cache always follows manifest order even though training shuffles rows.
        loader=DataLoader(original.dataset,batch_size=config["data"]["batch_size"],shuffle=False,
                          num_workers=0,collate_fn=original.collate_fn,pin_memory=True)
        count=len(loader.dataset)
        destination=folder/name
        destination.mkdir()
        shapes={"image_features":(count,49,512),
                "text_features":(count,config["data"]["max_length"],768),
                "attention_mask":(count,config["data"]["max_length"]),"labels":(count,)}
        arrays={key:np.lib.format.open_memmap(destination/f"{key}.npy",mode="w+",shape=shape,
                    dtype=np.float16 if "features" in key else np.uint8 if key=="attention_mask" else np.int64)
                for key,shape in shapes.items()}
        ids=[]
        for batch in loader:
            offset=len(ids)
            size=len(batch["sample_ids"])
            expected=[row["sample_id"] for row in loader.dataset.samples[offset:offset+size]]
            if batch["sample_ids"]!=expected:
                raise ValueError("Feature extraction order no longer matches manifest")
            image=encoders["image"](batch["images"].to("cuda"))
            text=encoders["text"](batch["input_ids"].to("cuda"),batch["attention_mask"].to("cuda"))
            if not torch.isfinite(image).all() or not torch.isfinite(text).all():
                raise FloatingPointError("Nonfinite encoder features")
            for key,tensor in (("image_features",image),("text_features",text),
                               ("attention_mask",batch["attention_mask"]),("labels",batch["labels"])):
                arrays[key][offset:offset+size]=tensor.detach().cpu().numpy()
            ids.extend(batch["sample_ids"])
            if len(ids)%2048==0 or len(ids)==count:
                print(f"{name}: {len(ids)}/{count}; elapsed {time.perf_counter()-started:.1f}s",flush=True)
        for array in arrays.values():
            array.flush()
            array._mmap.close()
        del array, arrays
        write_json(destination/"ids.json",ids)
        metadata["splits"][name]={"count":count,"shapes":{key:list(shape) for key,shape in shapes.items()},
                                  "file_sha256":{path.name:file_sha256(path) for path in destination.iterdir() if path.is_file()}}
        write_json(folder/"metadata.json",metadata)
    if identity!=cache_identity(config):
        raise ValueError("Input manifests changed during feature extraction")
    metadata.update(status="complete",elapsed_seconds=time.perf_counter()-started)
    write_json(folder/"metadata.json",metadata)
    print("Feature cache complete:",folder,flush=True)


if __name__=="__main__":
    main()
