import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.checkpoint_storage import retire_model_blobs


class StorageTests(unittest.TestCase):
    def test_only_model_blobs_removed_after_valid_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'models';folder.mkdir()
            (folder/'node_0.joblib').write_bytes(b'checkpoint')
            (folder/'seed_1.pt').write_bytes(b'checkpoint')
            (folder/'fit.json').write_text('{"fit_end":"2020-01-31"}')
            p=root/'pred.npz'
            np.savez(p,ids=[10],prediction=np.ones((1,28,3)))
            self.assertEqual(retire_model_blobs(folder,p,[10])[0],2)
            self.assertTrue((folder/'fit.json').exists())
            self.assertTrue(p.exists())

    def test_corrupt_prediction_prevents_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'models';folder.mkdir()
            blob=folder/'node_0.joblib';blob.write_bytes(b'checkpoint')
            p=root/'pred.npz'
            np.savez(p,ids=[10],prediction=np.full((1,28,3),np.nan))
            with self.assertRaises(ValueError):retire_model_blobs(folder,p)
            self.assertTrue(blob.exists())


if __name__=='__main__':unittest.main()
