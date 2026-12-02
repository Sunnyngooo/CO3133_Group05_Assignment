"""Offline input-contract tests; synthetic files, no model weight downloads."""

import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.src.utils.paths import ROOT

TRAINING_AVAILABLE = all(importlib.util.find_spec(name) is not None
                         for name in ("torch", "torchvision", "transformers"))
if TRAINING_AVAILABLE:
    from PIL import Image
    import torch
    from transformers import BertTokenizerFast

    from assignment3.src.data.dataset import NewsDataset
    from assignment3.src.data.loader import HeadlineCollator, build_dataloaders
    from assignment3.src.data.transforms import build_image_transform
    from assignment3.src.utils.config import load_config, validate_config


@unittest.skipUnless(TRAINING_AVAILABLE, "Install requirements-training.txt to test the model input pipeline")
class InputPipelineTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "data/assignment3").mkdir(parents=True, exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(dir=ROOT / "data/assignment3")
        self.root = Path(self.folder.name)
        self.mapping = self.root / "labels.json"
        self.mapping.write_text(json.dumps({"SensitiveClassA": 0, "SensitiveClassB": 1}), encoding="utf-8")
        vocab = self.root / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\nnews\n", encoding="utf-8")
        self.tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
        for label, color in enumerate(((255, 0, 0), (0, 0, 255))):
            Image.new("RGB", (80, 60), color).save(self.root / f"{label}.png")
        self.paths = {}
        for name in ("train", "validation", "test"):
            rows = [{"sample_id": f"{name}_{i}", "split": name,
                     "image_path": str(self.root / f"{i % 2}.png"),
                     "headline": "red news" if i % 2 == 0 else "blue " * 80,
                     "label": "SensitiveClassA" if i % 2 == 0 else "SensitiveClassB",
                     "label_id": i % 2, "article_url": "SECRET_LABEL_METADATA"}
                    for i in range(6)]
            path = self.root / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.paths[name] = path
        self.config = load_config()
        self.config["data"].update(batch_size=4, max_length=8, pin_memory=False)
        self.config["prepared_data"] = {f"{name}_manifest": str(path) for name, path in self.paths.items()}
        self.config["prepared_data"]["label_mapping"] = str(self.mapping)

    def tearDown(self):
        self.folder.cleanup()

    def dataset(self, split="train"):
        return NewsDataset(self.paths[split], self.mapping, build_image_transform(),
                           root=self.root, expected_split=split)

    def test_image_headline_label_alignment_and_input_only_fields(self):
        dataset = self.dataset()
        for i in range(len(dataset)):
            row = dataset[i]
            self.assertEqual(set(row), {"image", "headline", "label", "sample_id"})
            self.assertEqual(row["sample_id"], f"train_{i}")
            self.assertEqual(row["label"], i % 2)
            self.assertEqual(tuple(row["image"].shape), (3, 224, 224))
            # Constant red/blue fixtures keep the expected channel dominant after normalization.
            self.assertEqual(row["image"].mean(dim=(1, 2)).argmax().item(), 0 if i % 2 == 0 else 2)

    def test_padding_truncation_and_labels_have_correct_types(self):
        dataset = self.dataset()
        batch = HeadlineCollator(self.tokenizer, max_length=8)([dataset[0], dataset[1]])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
        self.assertEqual(batch["labels"].dtype, torch.long)
        self.assertEqual(batch["labels"].tolist(), [0, 1])
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(batch["attention_mask"][1].sum().item(), 8)
        self.assertTrue(torch.all(batch["input_ids"][batch["attention_mask"] == 0] == self.tokenizer.pad_token_id))
        self.assertEqual(batch["input_ids"][0, 1].item(), self.tokenizer.convert_tokens_to_ids("red"))
        self.assertNotIn("token_type_ids", batch)

    def test_same_seed_repeats_shuffle_and_evaluation_keeps_order_and_tail(self):
        first = build_dataloaders(self.config, tokenizer=self.tokenizer)
        second = build_dataloaders(self.config, tokenizer=self.tokenizer)
        self.assertEqual(next(iter(first["train"]))["sample_ids"], next(iter(second["train"]))["sample_ids"])
        ids = [sample for batch in first["validation"] for sample in batch["sample_ids"]]
        self.assertEqual(ids, [f"validation_{i}" for i in range(6)])
        a = self.dataset("validation")[0]["image"]
        b = self.dataset("validation")[0]["image"]
        self.assertTrue(torch.equal(a, b))

    def test_collator_and_loader_work_with_windows_spawn_workers(self):
        self.config["data"]["num_workers"] = 1
        loader = build_dataloaders(self.config, tokenizer=self.tokenizer)["validation"]
        self.assertEqual([sample for batch in loader for sample in batch["sample_ids"]],
                         [f"validation_{i}" for i in range(6)])

    def test_mismatched_label_and_wrong_split_are_rejected(self):
        rows = [json.loads(line) for line in self.paths["train"].read_text().splitlines()]
        rows[0]["label_id"] = 1
        self.paths["train"].write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "Label and label_id disagree"):
            self.dataset()
        with self.assertRaisesRegex(ValueError, "Unexpected split"):
            NewsDataset(self.paths["validation"], self.mapping, build_image_transform(),
                        root=self.root, expected_split="train")

    def test_invalid_settings_are_rejected_before_loading(self):
        for key, value in (("batch_size", 0), ("max_length", 0), ("num_workers", -1)):
            config = load_config()
            config["data"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(config)

    def test_unimodal_loaders_do_not_process_the_unused_modality(self):
        with patch("assignment3.src.data.dataset.Image.open", side_effect=AssertionError("image should not be opened")):
            loader = build_dataloaders(self.config, tokenizer=self.tokenizer, modalities=("text",),
                                       splits=("validation",))["validation"]
            batch = next(iter(loader))
            self.assertNotIn("images", batch)
            self.assertEqual(tuple(batch["input_ids"].shape), (4, 8))
        with patch("assignment3.src.data.loader.build_tokenizer", side_effect=AssertionError("tokenizer should not be loaded")):
            loader = build_dataloaders(self.config, modalities=("image",),
                                       splits=("validation",))["validation"]
            batch = next(iter(loader))
            self.assertNotIn("input_ids", batch)
            self.assertNotIn("attention_mask", batch)
            self.assertEqual(tuple(batch["images"].shape), (4, 3, 224, 224))


if __name__ == "__main__":
    unittest.main()
