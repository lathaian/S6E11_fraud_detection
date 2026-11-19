"""Tạo hoặc xác minh split chung, bảo toàn npz legacy hợp lệ."""
import argparse
from pathlib import Path
from src.data_loader import load_data, read_csv_checked
from src.split import get_or_create_split, metadata_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="splits/holdout.npz")
    parser.add_argument("--val-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Chỉ dùng khi cả nhóm đồng ý thay split; log cũ không còn so sánh trực tiếp.")
    args = parser.parse_args()

    path = Path(args.output)
    existed = path.exists()
    try:
        X, y, _, _ = load_data(args.data_dir)
        train_ids = read_csv_checked(Path(args.data_dir) / "train.csv")["id"]
        train_idx, val_idx = get_or_create_split(
            X, y, train_ids, path, val_size=args.val_size, seed=args.seed,
            overwrite=args.overwrite
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"Lỗi split: {exc}\n")
    print(f"{'Đã xác minh/tái dùng' if existed and not args.overwrite else 'Đã tạo'}: {path}")
    print(f"Metadata: {metadata_path(path)}")
    print(f"Train: {len(train_idx)} dong | Fraud: {y.iloc[train_idx].mean():.4%}")
    print(f"Validation: {len(val_idx)} dong | Fraud: {y.iloc[val_idx].mean():.4%}")

if __name__ == "__main__":
    main()
