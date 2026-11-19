"""Audit dữ liệu thật; tính số liệu lúc chạy, không hardcode kết quả Kaggle."""
import argparse
import pandas as pd
from src.data_loader import load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    try:
        X, y, X_test, test_ids = load_data(args.data_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"Lỗi dữ liệu: {exc}\n")
    print("=== DATA AUDIT (SO BO) ===")
    print("train shape (bao gom id,target):", (len(X), len(X.columns) + 2))
    print("test shape (bao gom id):", (len(X_test), len(X_test.columns) + 1))
    print("So features:", X.shape[1])
    print("\nFeature va kieu du lieu:")
    print(X.dtypes.to_string())
    print("\nMissing theo cot (train):")
    print(X.isna().sum().to_string())
    print("\nTarget count:")
    print(y.value_counts().sort_index().to_string())
    print("\nTarget percent:")
    print((100 * y.value_counts(normalize=True).sort_index()).round(2).to_string())
    print("\nTrain/test features match:", list(X.columns) == list(X_test.columns))
    print("Test IDs:", len(test_ids))
    print("\nMissing theo cột (test):")
    print(X_test.isna().sum().to_string())
    print("\nFeature rows trùng trong train:", int(X.duplicated().sum()))
    print("Feature rows trùng trong test:", int(X_test.duplicated().sum()))
    print("\nDtype train/test:")
    print(pd.DataFrame({"train": X.dtypes, "test": X_test.dtypes}).to_string())
    print("\nID duy nhất/không thiếu; sample ID/thứ tự: OK (loader đã kiểm tra).")
    print("Ghi chú: audit không chứng minh không có group/time/target leakage.")

if __name__ == "__main__":
    main()
