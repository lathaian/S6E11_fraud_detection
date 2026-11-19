import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.split import get_split, save_split, load_split
from src.evaluate import evaluate
from src.submission import create_submission


class BaseCodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.train = pd.DataFrame({"id": list(range(40)),
                                   "amount": list(range(40)),
                                   "device": ["phone", "web"] * 20,
                                   "is_fraud": [0, 1] * 20})
        self.test = pd.DataFrame({"id": [40, 41, 42],
                                  "amount": [50, 40, 60],
                                  "device": ["web", "phone", "web"]})
        self.sample = pd.DataFrame({"id": [40, 41, 42],
                                    "is_fraud": [0.5, 0.5, 0.5]})
        self.train.to_csv(self.folder / "train.csv", index=False)
        self.test.to_csv(self.folder / "test.csv", index=False)
        self.sample.to_csv(self.folder / "sample_submission.csv", index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loader(self):
        X, y, X_test, ids = load_data(self.folder)
        self.assertEqual(X.shape, (40, 2))
        self.assertEqual(X.columns.tolist(), X_test.columns.tolist())
        self.assertEqual(y.tolist(), [0, 1] * 20)
        self.assertEqual(ids.tolist(), [40, 41, 42])

    def test_split_stable_and_stratified(self):
        X, y, _, _ = load_data(self.folder)
        a, b = get_split(X, y, seed=42)
        a2, b2 = get_split(X, y, seed=42)
        self.assertEqual(len(a), 32)
        self.assertEqual(len(b), 8)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a) | set(b), set(range(40)))
        self.assertEqual(y.iloc[a].mean(), 0.5)
        self.assertEqual(y.iloc[b].mean(), 0.5)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
        path = save_split(a, b, self.folder / "splits.npz")
        x, z = load_split(path)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, z)

    def test_evaluate(self):
        self.assertEqual(evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), 1.0)
        with self.assertRaises(ValueError):
            evaluate([0, 1], [0.1, 1.5])

    def test_submission(self):
        _, _, _, ids = load_data(self.folder)
        dest = self.folder / "results" / "submission.csv"
        create_submission(ids, [0.1, 0.2, 0.3], dest,
                          self.folder / "sample_submission.csv")
        df = pd.read_csv(dest)
        self.assertEqual(list(df.columns), ["id", "is_fraud"])
        self.assertEqual(df["id"].tolist(), [40, 41, 42])
        with self.assertRaises(ValueError):
            create_submission(ids, [np.nan, 0.1, 0.2], dest,
                              self.folder / "sample_submission.csv")


if __name__ == "__main__":
    unittest.main()
