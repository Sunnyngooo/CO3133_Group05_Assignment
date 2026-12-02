"""Head contracts, masked pooling and gradient propagation using synthetic features."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch", "torchvision", "transformers"))
if AVAILABLE:
    import torch
    from assignment3.src.models.factory import build_classifier
    from assignment3.src.models.representations import masked_mean_pool
    from assignment3.src.utils.config import load_config


@unittest.skipUnless(AVAILABLE, "Install training dependencies")
class ClassifierTests(unittest.TestCase):
    def test_masked_pooling_matches_known_answer_and_ignores_padding(self):
        tokens = torch.tensor([[[1., 3.], [3., 5.], [float('nan'), float('inf')]]])
        result = masked_mean_pool(tokens, torch.tensor([[1, 1, 0]]))
        self.assertTrue(torch.equal(result, torch.tensor([[2., 4.]])))

    def test_all_baselines_output_logits_and_backpropagate(self):
        features = {"image_features": torch.randn(3, 49, 512),
                    "text_features": torch.randn(3, 8, 768),
                    "attention_mask": torch.tensor([[1,1,1,1,0,0,0,0]] * 3)}
        for name in ("image_only", "text_only", "concat"):
            with self.subTest(model=name):
                config = load_config()
                config["model"].update(name=name, fusion_dim=16, hidden_dim=16, dropout=0)
                model = build_classifier(config, num_classes=24)
                logits = model(features)
                self.assertEqual(tuple(logits.shape), (3, 24))
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 10, 23]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_padding_changes_do_not_change_text_or_concat_predictions(self):
        features = {"image_features": torch.randn(2,49,512),
                    "text_features": torch.randn(2,8,768),
                    "attention_mask": torch.tensor([[1,1,1,0,0,0,0,0]] * 2)}
        for name in ("text_only", "concat"):
            config = load_config()
            config["model"].update(name=name, fusion_dim=16, hidden_dim=16, dropout=0)
            model = build_classifier(config, 24).eval()
            before = model(features)
            changed = {**features, "text_features": features["text_features"].clone()}
            changed["text_features"][:,3:] = torch.randn(2,5,768)*100
            self.assertTrue(torch.allclose(before, model(changed), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
