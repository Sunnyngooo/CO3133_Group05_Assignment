"""CPU-only F2 contracts and exact architecture equivalence of F1 ablation."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
AVAILABLE=all(importlib.util.find_spec(name) is not None for name in ("torch","torchvision","transformers"))
if AVAILABLE:
    import torch
    from assignment3.src.models.fusion import ConcatClassifier,CrossAttentionClassifier
    from assignment3.src.models.factory import build_classifier
    from assignment3.src.utils.config import load_config,validate_config


@unittest.skipUnless(AVAILABLE,"Install training dependencies")
class CrossAttentionTests(unittest.TestCase):
    def features(self):
        return {"image_features":torch.randn(2,49,512),"text_features":torch.randn(2,8,768),
                "attention_mask":torch.tensor([[1,1,1,0,0,0,0,0]]*2)}

    def test_f2_shape_and_attention_gradient(self):
        config=load_config()
        config["model"].update(name="cross_attention",fusion_dim=16,hidden_dim=16,
                               attention_heads=4,dropout=0)
        validate_config(config)
        model=build_classifier(config,24)
        logits=model(self.features())
        self.assertEqual(tuple(logits.shape),(2,24))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,23])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(model.attention.in_proj_weight.grad.abs().sum().item(),0)

    def test_query_padding_cannot_change_predictions(self):
        model=CrossAttentionClassifier(24,16,16,0,4).eval()
        features=self.features()
        first=model(features)
        features["text_features"][:,3:]=torch.randn(2,5,768)*100
        self.assertTrue(torch.allclose(first,model(features),atol=1e-6))

    def test_remove_attention_is_exactly_f1(self):
        f1=ConcatClassifier(24,16,16,0).eval()
        ablation=CrossAttentionClassifier(24,16,16,0,4,use_attention=False).eval()
        ablation.load_state_dict(f1.state_dict(),strict=True)
        features=self.features()
        self.assertTrue(torch.equal(f1(features),ablation(features)))
        self.assertEqual(sum(p.numel() for p in f1.parameters()),sum(p.numel() for p in ablation.parameters()))


if __name__=="__main__":
    unittest.main()
