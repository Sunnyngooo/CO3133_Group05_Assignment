"""Check ID alignment, dtype conversion and cache identity protection."""

import importlib.util
from contextlib import ExitStack
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
AVAILABLE=importlib.util.find_spec("torch") is not None
if AVAILABLE:
    import numpy as np
    import torch
    from assignment3.src.data.feature_cache import CachedFeatureDataset


@unittest.skipUnless(AVAILABLE,"Install training dependencies")
class FeatureCacheTests(unittest.TestCase):
    def test_alignment_serialization_and_wrong_cache_rejected(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            folder=Path(directory)
            split=folder/"train"
            split.mkdir()
            (folder/"metadata.json").write_text(json.dumps({"status":"complete","identity":{"version":1},"splits":{"train":{"count":2}}}))
            (split/"ids.json").write_text(json.dumps(["red","blue"]))
            np.save(split/"image_features.npy",np.stack([np.ones((49,512)),np.zeros((49,512))]).astype(np.float16))
            np.save(split/"text_features.npy",np.zeros((2,4,768),dtype=np.float16))
            np.save(split/"attention_mask.npy",np.array([[1,1,0,0],[1,1,1,0]],dtype=np.uint8))
            np.save(split/"labels.npy",np.array([1,0],dtype=np.int64))
            dataset=stack.enter_context(CachedFeatureDataset(folder,"train",expected_identity={"version":1}))
            self.assertEqual(dataset[0]["sample_ids"],"red")
            self.assertEqual(dataset[0]["labels"],1)
            self.assertEqual(dataset[0]["image_features"].dtype,torch.float32)
            restored=stack.enter_context(pickle.loads(pickle.dumps(dataset)))
            self.assertEqual(restored[1]["labels"],0)
            self.assertEqual(restored[1]["sample_ids"],"blue")
            image_only=stack.enter_context(CachedFeatureDataset(folder,"train",modalities=("image",)))
            self.assertNotIn("text_features",image_only[0])
            with self.assertRaisesRegex(ValueError,"does not match"):
                CachedFeatureDataset(folder,"train",expected_identity={"version":2})
            dataset.close()
            restored.close()
            image_only.close()
            dataset.close()  # Explicit cleanup and context cleanup are idempotent.
            path=split/"attention_mask.npy"
            renamed=path.with_suffix(".released")
            path.rename(renamed)  # Windows rejects this while an mmap is open.
            self.assertEqual(dataset.arrays,{})
        self.assertFalse(folder.exists())


if __name__=="__main__":
    unittest.main()
