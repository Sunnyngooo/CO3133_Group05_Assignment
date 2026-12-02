"""Disk-backed frozen features, keyed by fixed manifests and encoder settings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from assignment3.src.utils.config import resolve_path


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_identity(config):
    prepared = config["prepared_data"]
    return {"manifests": {name:file_sha256(resolve_path(prepared[f"{name}_manifest"]))
                          for name in ("train","validation","test")},
            "label_mapping":file_sha256(resolve_path(prepared["label_mapping"])),
            "image_weights":"resnet18-f37072fd",
            "image_transform":"IMAGENET1K_V1 resize256 bilinear centercrop224 RGB normalization",
            "text_encoder":config["model"]["text_encoder"],
            "text_revision":config["model"]["text_revision"],
            "max_length":config["data"]["max_length"],"padding_side":"right",
            "dtype":"float16", "image_shape":[49,512],"text_dim":768}


class CachedFeatureDataset(Dataset):
    def __init__(self, cache_dir, split, modalities=("image","text"), expected_identity=None):
        self.folder=Path(cache_dir)/split
        metadata=json.loads((Path(cache_dir)/"metadata.json").read_text(encoding="utf-8"))
        if metadata.get("status")!="complete":
            raise ValueError("Feature cache is incomplete")
        if expected_identity is not None and metadata["identity"]!=expected_identity:
            raise ValueError("Feature cache does not match manifests/encoders/preprocessing")
        self.info=metadata["splits"][split]
        self.ids=json.loads((self.folder/"ids.json").read_text(encoding="utf-8"))
        self.modalities=tuple(modalities)
        self.arrays={}
        if len(self.ids)!=self.info["count"]:
            raise ValueError("Feature IDs/count do not match")

    def __len__(self):
        return len(self.ids)

    def _array(self,name):
        if name not in self.arrays:
            self.arrays[name]=np.load(self.folder/f"{name}.npy",mmap_mode="r",allow_pickle=False)
        return self.arrays[name]

    def __getitem__(self,index):
        row={"labels":int(self._array("labels")[index]),"sample_ids":self.ids[index]}
        if "image" in self.modalities:
            row["image_features"]=torch.from_numpy(np.array(self._array("image_features")[index],dtype=np.float32))
        if "text" in self.modalities:
            row["text_features"]=torch.from_numpy(np.array(self._array("text_features")[index],dtype=np.float32))
            row["attention_mask"]=torch.from_numpy(np.array(self._array("attention_mask")[index],dtype=np.int64))
        return row

    def __getstate__(self):
        return {**self.__dict__,"arrays":{}}

    def close(self):
        """Release memory-mapped files before Windows cleanup or replacement.

        __getitem__ returns copies, so returned tensors do not hold views into
        these mappings. A later read lazily reopens the required arrays.
        """
        arrays = getattr(self, "arrays", {})
        self.arrays = {}
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()
