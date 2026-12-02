"""Load and validate the input-pipeline settings, separate from prepared data."""

from pathlib import Path
import math

import yaml

from assignment3.src.utils.paths import ROOT


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path="configs/assignment3-training.yaml"):
    config = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8"))
    validate_config(config)
    prepared = yaml.safe_load(resolve_path(config["data_config"]).read_text(encoding="utf-8"))
    required = ("train_manifest", "validation_manifest", "test_manifest", "label_mapping")
    if not isinstance(prepared, dict) or any(not prepared.get(key) for key in required):
        raise ValueError("Prepared-data configuration must identify all fixed manifests and label mapping")
    return {**config, "prepared_data": prepared}


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("Input-pipeline config must be a mapping")
    for section in ("experiment", "data", "model"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    for key in ("data_config", "cache_dir"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"{key} must be a nonempty path string")
    for section, key, minimum in (("experiment", "seed", 0), ("data", "batch_size", 1),
                                  ("data", "num_workers", 0), ("data", "max_length", 2)):
        value = config[section].get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{section}.{key} must be an integer >= {minimum}")
    for section, key in (("experiment", "deterministic"), ("data", "pin_memory")):
        if type(config[section].get(key)) is not bool:
            raise ValueError(f"{section}.{key} must be boolean")
    model = config["model"]
    if model.get("image_encoder") != "resnet18" or model.get("image_weights") != "IMAGENET1K_V1":
        raise ValueError("This input pipeline implements ResNet-18 IMAGENET1K_V1 preprocessing")
    for key in ("text_encoder", "text_revision"):
        if not isinstance(model.get(key), str) or not model[key]:
            raise ValueError(f"model.{key} must be a nonempty string")
    if model.get("name", "concat") not in ("image_only", "text_only", "concat", "cross_attention"):
        raise ValueError("Unknown model.name")
    for key in ("fusion_dim", "hidden_dim"):
        value = model.get(key, 256)
        if type(value) is not int or value < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    if model.get("name")=="cross_attention":
        heads=model.get("attention_heads",4)
        if type(heads) is not int or heads<1 or model.get("fusion_dim",256)%heads:
            raise ValueError("attention_heads must be positive and divide fusion_dim")
    dropout = model.get("dropout", 0.1)
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("model.dropout must be in [0,1)")
    if "training" in config:
        training = config["training"]
        if not isinstance(training, dict):
            raise ValueError("training must be a mapping")
        for key in ("epochs", "patience"):
            if type(training.get(key)) is not int or training[key] < 1:
                raise ValueError(f"training.{key} must be positive")
        for key in ("lr", "weight_decay"):
            value = training.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value < 0 or (key=="lr" and value==0):
                raise ValueError(f"Invalid training.{key}")
        if training.get("optimizer") != "adamw":
            raise ValueError("Only AdamW is configured for these baselines")
