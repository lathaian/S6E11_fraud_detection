"""Holdout chung: indices + metadata nhận diện dữ liệu, không sao chép CSV.

Random stratified là baseline; không chứng minh không có leakage theo nhóm/thời gian.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from src.data_loader import validate_ids
from src.validation import binary_target


def validate_split(train_idx, val_idx, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra vị trí nguyên, không trùng/giao, đúng bounds, phủ mọi dòng."""
    arrays = tuple(np.asarray(a) for a in (train_idx, val_idx))
    for a in arrays:
        if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
            raise ValueError("Split phải là hai vector chỉ số nguyên một chiều không rỗng.")
        if (a < 0).any() or (a >= n_rows).any():
            raise ValueError("Split có vị trí dòng ngoài phạm vi dữ liệu.")
    combined = np.concatenate(arrays)
    if len(combined) != n_rows or np.unique(combined).size != n_rows:
        raise ValueError("Split có dòng trùng, giao nhau hoặc không phủ đầy đủ dữ liệu.")
    return arrays


def get_split(X, y, val_size: float = 0.20, seed: int = 42):
    """Sinh indices dùng với .iloc; dùng get_or_create_split cho dữ liệu thật."""
    target = binary_target(y)
    if len(X) != len(target):
        raise ValueError("X và y phải có cùng số dòng.")
    if not isinstance(val_size, (int, float)) or not 0 < val_size < 1:
        raise ValueError("val_size phải nằm giữa 0 và 1.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed phải là số nguyên từ 0 đến 2**32 - 1.")
    try:
        train_idx, val_idx = train_test_split(
            np.arange(len(target)), test_size=val_size, random_state=seed, stratify=target
        )
        binary_target(target[train_idx])
        binary_target(target[val_idx])
    except ValueError as exc:
        raise ValueError(f"Không thể chia stratified với hai lớp ở mỗi phần: {exc}") from exc
    return validate_split(train_idx, val_idx, len(target))


def metadata_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".meta.json")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_hash(frame: pd.DataFrame) -> str:
    """Hash theo thứ tự hàng/cột, kiểu và giá trị; không phụ thuộc index pandas."""
    digest = hashlib.sha256()
    schema = [(str(c), str(t)) for c, t in zip(frame.columns, frame.dtypes)]
    digest.update(json.dumps(schema, ensure_ascii=False).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def _distribution(target: np.ndarray) -> dict:
    return {str(c): {"count": int((target == c).sum()),
                     "fraction": float((target == c).mean())} for c in (0, 1)}


def split_metadata(X, y, train_ids, train_idx, val_idx, val_size=0.20, seed=42) -> dict:
    """Fingerprint toàn bộ X/y và ordered IDs, không chỉ row count."""
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X phải là pandas DataFrame để xác minh schema và giá trị.")
    target = binary_target(y)
    ids = pd.Series(train_ids).reset_index(drop=True)
    validate_ids(ids, "train_ids")
    if len(X) != len(target) or len(ids) != len(X):
        raise ValueError("X, y, train_ids phải cùng số dòng và cùng thứ tự gốc.")
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("X/y phải có cùng index và thứ tự.")
    validate_split(train_idx, val_idx, len(X))
    return {
        "format_version": 1, "strategy": "stratified_random_holdout",
        "seed": seed, "val_size": val_size, "n_rows": len(X),
        "n_train": len(train_idx), "n_validation": len(val_idx),
        "ordered_ids_sha256": _frame_hash(ids.rename("id").to_frame()),
        "features_sha256": _frame_hash(X),
        "target_sha256": _frame_hash(pd.Series(target, name="is_fraud").to_frame()),
        "class_distribution": {"all": _distribution(target),
                               "train": _distribution(target[train_idx]),
                               "validation": _distribution(target[val_idx])},
    }
def save_split(train_idx, val_idx, path="splits/holdout.npz", *, metadata=None, overwrite=False) -> Path:
    """API thấp: ghi indices; metadata tùy chọn. Không tự ghi đè split cũ.

    Sử dụng get_or_create_split để kiểm tra cả danh tính dữ liệu khi làm việc nhóm.
    """
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Split phải có đuôi .npz.")
    train_idx, val_idx = validate_split(train_idx, val_idx, len(train_idx) + len(val_idx))
    meta_path = metadata_path(path)
    if not overwrite and (path.exists() or meta_path.exists()):
        raise FileExistsError(f"Split/metadata đã tồn tại: {path}; không tự ghi đè.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mode vẫn bảo vệ khỏi ghi đè nếu một tiến trình khác vừa tạo file.
    with path.open("wb" if overwrite else "xb") as handle:
        np.savez_compressed(handle, train_idx=train_idx, val_idx=val_idx)
    if metadata is not None:
        _write_metadata(path, metadata, overwrite=overwrite)
    elif overwrite and meta_path.exists():
        # Không để metadata cũ nhận diện nhầm artifact mới do API thấp ghi đè.
        meta_path.unlink()
    return path


def _write_metadata(path: Path, metadata: dict, *, overwrite=False) -> None:
    payload = {**metadata, "npz_sha256": _file_hash(path),
               "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                            "scikit_learn": sklearn.__version__}}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with metadata_path(path).open("w" if overwrite else "x", encoding="utf-8") as handle:
        handle.write(encoded + "\n")


def load_split(path="splits/holdout.npz"):
    """API thấp: kiểm tra cấu trúc indices; chưa xác minh danh tính dataset.

    Không load pickle. Dùng get_or_create_split trước mỗi experiment thật.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có {path}; chạy python -m scripts.prepare_split.")
    try:
        with np.load(path, allow_pickle=False) as archive:
            train_idx, val_idx = archive["train_idx"], archive["val_idx"]
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"Không đọc được split {path}: {exc}") from exc
    return validate_split(train_idx, val_idx, len(train_idx) + len(val_idx))


def get_or_create_split(
    X, y, train_ids, path="splits/holdout.npz", *, val_size=0.20, seed=42, overwrite=False
):
    """Dùng chung: tạo mới, tái dùng hoặc báo lỗi; không âm thầm chia lại.

    Legacy chỉ có indices: đối chiếu CHÍNH XÁC với split sinh bởi seed/ratio hiện tại,
    rồi ghi sidecar metadata lần đầu, giữ nguyên bytes npz. Không thể chứng minh
    dataset lịch sử khi legacy chưa từng có fingerprint; sidecar gắn dữ liệu hiện tại.
    """
    path = Path(path)
    # Đồng thời kiểm tra cấu hình và khả năng stratify trước mọi thao tác ghi.
    expected_train, expected_val = get_split(X, y, val_size=val_size, seed=seed)
    if path.exists() and not overwrite:
        train_idx, val_idx = load_split(path)
        validate_split(train_idx, val_idx, len(X))
        if not (np.array_equal(train_idx, expected_train) and np.array_equal(val_idx, expected_val)):
            raise ValueError("Split không khớp seed/tỷ lệ/thứ tự nhãn hiện tại. Không tự chia lại.")
        current = split_metadata(X, y, train_ids, train_idx, val_idx, val_size, seed)
        meta_path = metadata_path(path)
        if meta_path.exists():
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Metadata split không đọc được: {meta_path}.") from exc
            if not isinstance(saved, dict):
                raise ValueError("Metadata split phải là JSON object.")
            differences = [key for key, value in current.items() if saved.get(key) != value]
            if saved.get("npz_sha256") != _file_hash(path):
                differences.append("npz_sha256")
            if differences:
                raise ValueError(f"Split không khớp dataset/config/artifact: {differences}. Không ghi đè.")
        else:
            _write_metadata(path, {**current, "legacy_adopted": True})
        return train_idx, val_idx
    current = split_metadata(X, y, train_ids, expected_train, expected_val, val_size, seed)
    save_split(expected_train, expected_val, path, metadata=current, overwrite=overwrite)
    return expected_train, expected_val
