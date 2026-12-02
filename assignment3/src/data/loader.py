"""Batch image tensors and padded DistilBERT headline tokens."""

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from assignment3.src.data.dataset import NewsDataset
from assignment3.src.data.transforms import build_image_transform
from assignment3.src.utils.config import resolve_path
from assignment3.src.utils.seed import make_generator, seed_worker


class HeadlineCollator:
    """Top-level callable so Windows DataLoader workers can pickle it."""

    def __init__(self, tokenizer, max_length=64, modalities=("image", "text")):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.modalities = tuple(modalities)

    def __call__(self, samples):
        headlines = [row["headline"] for row in samples]
        result = {"labels": torch.tensor([row["label"] for row in samples], dtype=torch.long),
                  "sample_ids": [row["sample_id"] for row in samples], "headlines": headlines}
        if "image" in self.modalities:
            result["images"] = torch.stack([row["image"] for row in samples])
        if "text" in self.modalities:
            tokens = self.tokenizer(headlines, padding="max_length", truncation=True,
                                    max_length=self.max_length, return_tensors="pt",
                                    return_token_type_ids=False)
            result.update(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
        return result


def build_tokenizer(config, local_files_only=False):
    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["text_encoder"], revision=model["text_revision"], use_fast=True,
        cache_dir=str(resolve_path(config["cache_dir"])), local_files_only=local_files_only,
    )
    tokenizer.padding_side = "right"
    return tokenizer


def build_dataloaders(config, tokenizer=None, local_files_only=False,
                      modalities=("image", "text"), splits=("train", "validation", "test")):
    if not modalities or not set(modalities) <= {"image", "text"}:
        raise ValueError("modalities must contain image and/or text")
    if tokenizer is None and "text" in modalities:
        tokenizer = build_tokenizer(config, local_files_only)
    settings = config["data"]
    prepared = config["prepared_data"]
    collate = HeadlineCollator(tokenizer, settings["max_length"], modalities)
    transform = build_image_transform() if "image" in modalities else None
    loaders = {}
    for name in splits:
        offset = {"train": 0, "validation": 1, "test": 2}[name]
        dataset = NewsDataset(resolve_path(prepared[f"{name}_manifest"]),
                              resolve_path(prepared["label_mapping"]), transform,
                              expected_split=name, modalities=modalities)
        loaders[name] = DataLoader(
            dataset, batch_size=settings["batch_size"], shuffle=name == "train",
            num_workers=settings["num_workers"], collate_fn=collate,
            generator=make_generator(config["experiment"]["seed"] + offset),
            worker_init_fn=seed_worker,
            pin_memory=settings["pin_memory"] and torch.cuda.is_available(),
            drop_last=False,
        )
    return loaders
