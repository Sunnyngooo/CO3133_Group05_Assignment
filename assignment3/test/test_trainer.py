"""Check optimizer learning, metric aggregation and validation-only selection."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch","sklearn"))
if AVAILABLE:
    import torch
    from assignment3.src.engine.evaluator import evaluate
    from assignment3.src.engine.trainer import fit, is_better

    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear=torch.nn.Linear(2,2)

        def forward(self,batch):
            return self.linear(batch["features"])


@unittest.skipUnless(AVAILABLE,"Install training dependencies")
class TrainerTests(unittest.TestCase):
    def test_continuation_keeps_prefix_and_respects_total_epoch_budget(self):
        model=ToyClassifier()
        optimizer=torch.optim.SGD(model.parameters(),lr=0.1)
        prefix=[{"epoch":i,"train_metrics":{},"val_metrics":{"macro_f1":0.8,"loss":0.2}} for i in range(1,6)]
        state={"history":prefix,"best_metrics":{"macro_f1":0.8,"loss":0.2},"best_epoch":5}
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print"), \
                patch("assignment3.src.engine.trainer.train_one_epoch",return_value={"loss":0.1}) as train, \
                patch("assignment3.src.engine.trainer.evaluate",return_value=({"macro_f1":0.9,"loss":0.1},{})):
            result=fit(model,[],[],torch.nn.CrossEntropyLoss(),optimizer,"cpu",2,7,3,
                       Path(folder)/"best.pt",{},resume_state=state,last_checkpoint_path=Path(folder)/"last.pt")
            self.assertEqual(train.call_count,2)
            self.assertEqual([row["epoch"] for row in result["history"]],list(range(1,8)))
            self.assertEqual(result["best_epoch"],6)
            self.assertTrue((Path(folder)/"last.pt").is_file())

    def test_selection_uses_f1_then_loss(self):
        best={"macro_f1":0.7,"loss":0.3}
        self.assertTrue(is_better({"macro_f1":0.8,"loss":2},best))
        self.assertTrue(is_better({"macro_f1":0.7,"loss":0.2},best))
        self.assertFalse(is_better({"macro_f1":0.6,"loss":0.1},best))

    def test_toy_training_learns_and_checkpoint_can_be_evaluated(self):
        torch.manual_seed(44)
        rows=[{"features":torch.tensor([-1.,-1.]) if i%2==0 else torch.tensor([1.,1.]),
               "labels":i%2,"sample_ids":str(i)} for i in range(16)]
        loader=torch.utils.data.DataLoader(rows,batch_size=8)
        model=ToyClassifier()
        optimizer=torch.optim.SGD(model.parameters(),lr=0.2)
        loss_fn=torch.nn.CrossEntropyLoss()
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print"):
            result=fit(model,loader,loader,loss_fn,optimizer,"cpu",2,10,3,
                       Path(folder)/"best.pt",{"seed":44},Path(folder)/"history.json")
            metrics,predictions=evaluate(model,loader,loss_fn,"cpu",2)
            self.assertEqual(metrics["accuracy"],1)
            self.assertEqual(metrics["macro_f1"],1)
            self.assertEqual(predictions["y_true"],predictions["y_pred"])
            self.assertEqual(result["best_macro_f1"],1)
            self.assertTrue((Path(folder)/"best.pt").is_file())


if __name__=="__main__":
    unittest.main()
