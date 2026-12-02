"""Check frozen encoder contracts offline, without pretrained weight downloads."""

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

AVAILABLE = all(importlib.util.find_spec(name) is not None
                for name in ("torch", "torchvision", "transformers"))
if AVAILABLE:
    import torch
    from torch import nn
    from transformers import DistilBertConfig, DistilBertModel
    from assignment3.src.models.encoders import ImageEncoder, TextEncoder


@unittest.skipUnless(AVAILABLE, "Install requirements-training.txt to check encoders")
class EncoderTests(unittest.TestCase):
    def text_encoder(self):
        config = DistilBertConfig(vocab_size=32, max_position_embeddings=64,
                                 n_layers=1, n_heads=2, dim=24, hidden_dim=48,
                                 dropout=0.5, attention_dropout=0.5,
                                 attn_implementation="eager")
        return TextEncoder(backbone=DistilBertModel(config))

    def test_image_spatial_shape_and_batchnorm_stays_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            encoder = ImageEncoder(folder, pretrained=False)
            parent = nn.Sequential(encoder)
            parent.train()
            self.assertFalse(encoder.training)
            before = {name: value.clone() for name, value in encoder.named_buffers()}
            result = encoder(torch.rand(2, 3, 224, 224))
            self.assertEqual(tuple(result.shape), (2, 49, 512))
            self.assertFalse(result.requires_grad)
            self.assertTrue(all(not parameter.requires_grad for parameter in encoder.parameters()))
            for name, value in encoder.named_buffers():
                self.assertTrue(torch.equal(before[name], value), name)

    def test_text_padding_does_not_change_valid_token_features(self):
        encoder = self.text_encoder()
        encoder.train()
        self.assertFalse(encoder.backbone.training)
        tokens = torch.tensor([[2, 5, 6, 3, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        changed = tokens.clone()
        changed[:, 4:] = 17
        first = encoder(tokens, mask)
        second = encoder(changed, mask)
        self.assertEqual(tuple(first.shape), (1, 6, 24))
        self.assertTrue(torch.allclose(first[:, :4], second[:, :4], atol=1e-6))
        self.assertTrue(torch.equal(first, encoder(tokens, mask)))

    def test_downstream_head_can_backpropagate_without_encoder_gradients(self):
        encoder = self.text_encoder()
        head = nn.Linear(24, 3)
        features = encoder(torch.tensor([[2, 5, 3]]), torch.ones(1, 3, dtype=torch.long))
        logits = head(features.mean(dim=1))
        nn.functional.cross_entropy(logits, torch.tensor([1])).backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
