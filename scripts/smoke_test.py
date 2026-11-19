"""Nối module bằng dữ liệu tổng hợp + DummyClassifier; không phải model thi."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.data_loader import load_data
from src.experiment import run_experiment
from src.split import get_or_create_split
from src.submission import create_submission
from src.validation import positive_probabilities


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        train = pd.DataFrame({"id": range(100), "amount": np.arange(100) + 1.,
                              "device": ["phone", "web"] * 50,
                              "is_fraud": [0] * 80 + [1] * 20})
        test = pd.DataFrame({"id": [100, 101, 102], "amount": [8., 9., 10.],
                             "device": ["new_device", "phone", "web"]})
        train.to_csv(folder / "train.csv", index=False)
        test.to_csv(folder / "test.csv", index=False)
        pd.DataFrame({"id": test.id, "is_fraud": 0.}).to_csv(
            folder / "sample_submission.csv", index=False
        )
        X, y, X_test, test_ids = load_data(folder)
        split = folder / "splits/holdout.npz"
        train_idx, val_idx = get_or_create_split(X, y, train.id, split)
        reused = get_or_create_split(X, y, train.id, split)
        assert np.array_equal(val_idx, reused[1])
        pipeline = Pipeline([("demo_only", DummyClassifier(strategy="prior"))])
        report = run_experiment(pipeline, X, y, train_idx, val_idx,
                                model_name="DEMO_ONLY_dummy", output_path=folder / "run.json")
        assert report["roc_auc"] == 0.5
        final_pipeline = Pipeline([("demo_only", DummyClassifier(strategy="prior"))])
        final_pipeline.fit(X, y)
        path = create_submission(test_ids, positive_probabilities(final_pipeline, X_test),
                                 folder / "submission.csv", folder / "sample_submission.csv")
        assert len(pd.read_csv(path)) == len(test)
        print("SMOKE TEST OK — dữ liệu tổng hợp, DummyClassifier; ROC-AUC demo = 0.5.")
        print("Đã kiểm tra loader → split/reuse → fit holdout → JSON → refit → submission.")
        print("Mọi artifact demo nằm trong thư mục tạm; không dùng CSV Kaggle.")


if __name__ == "__main__":
    main()
