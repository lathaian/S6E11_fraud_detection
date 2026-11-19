import json

import numpy as np
import pytest

from src.data_loader import load_data
from src.split import (get_or_create_split, get_split, load_split, metadata_path,
                       save_split, validate_split)


def test_reproducible_stratified_reuse(csv_data):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    path = folder / "holdout.npz"
    a, b = get_or_create_split(X, y, train.id, path)
    original = path.read_bytes(), metadata_path(path).read_bytes()
    a2, b2 = get_or_create_split(X, y, train.id, path)
    assert (len(a), len(b)) == (80, 20)
    assert y.iloc[a].mean() == y.iloc[b].mean() == .2
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(b, b2)
    assert original == (path.read_bytes(), metadata_path(path).read_bytes())
    meta = json.loads(metadata_path(path).read_text(encoding="utf-8"))
    assert meta["seed"] == 42 and len(meta["ordered_ids_sha256"]) == 64


@pytest.mark.parametrize("a,b,n", [([0, 1], [1, 2], 4), ([0, 0], [1, 2], 4),
                                  ([0], [2], 3), ([0], [3], 2), ([-1], [1], 2),
                                  ([0.0], [1.0], 2), ([], [0, 1], 2),
                                  ([[0]], [1], 2), ([True], [False], 2)])
def test_invalid_partitions(a, b, n):
    with pytest.raises(ValueError):
        validate_split(a, b, n)


@pytest.mark.parametrize("change", ["id_order", "id_value", "feature", "feature_order", "label", "seed", "ratio"])
def test_dataset_or_configuration_mismatch(csv_data, change):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    path = folder / "holdout.npz"
    get_or_create_split(X, y, train.id, path)
    ids = train.id.copy()
    kwargs = {}
    if change == "id_order":
        ids = ids.iloc[::-1].reset_index(drop=True)
    elif change == "id_value":
        ids.iloc[0] = 999
    elif change == "feature":
        X.iloc[0, 0] += 1
    elif change == "feature_order":
        X = X[X.columns[::-1]]
    elif change == "label":
        y.iloc[0], y.iloc[80] = 1, 0
    elif change == "seed":
        kwargs["seed"] = 7
    else:
        kwargs["val_size"] = .3
    before = path.read_bytes(), metadata_path(path).read_bytes()
    with pytest.raises(ValueError):
        get_or_create_split(X, y, ids, path, **kwargs)
    assert before == (path.read_bytes(), metadata_path(path).read_bytes())


def test_legacy_adoption_preserves_npz(csv_data):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    a, b = get_split(X, y)
    path = folder / "legacy.npz"
    np.savez(path, train_idx=a, val_idx=b)
    before = path.read_bytes()
    get_or_create_split(X, y, train.id, path)
    assert path.read_bytes() == before
    assert json.loads(metadata_path(path).read_text(encoding="utf-8"))["legacy_adopted"]


def test_refuse_overwrite_and_explicit_replacement(csv_data):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    path = folder / "holdout.npz"
    a, b = get_or_create_split(X, y, train.id, path)
    with pytest.raises(FileExistsError):
        save_split(a, b, path)
    new_a, _ = get_or_create_split(X, y, train.id, path, seed=5, overwrite=True)
    assert not np.array_equal(new_a, a)
    get_or_create_split(X, y, train.id, path, seed=5)


def test_corrupt_metadata_and_archive(csv_data):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    path = folder / "holdout.npz"
    get_or_create_split(X, y, train.id, path)
    metadata_path(path).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="khớp"):
        get_or_create_split(X, y, train.id, path)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        load_split(path)


def test_id_length_and_duplicates(csv_data):
    folder, train, *_ = csv_data
    X, y, *_ = load_data(folder)
    for ids in (train.id.iloc[:-1], train.id * 0):
        with pytest.raises(ValueError):
            get_or_create_split(X, y, ids, folder / "holdout.npz")
    assert not (folder / "holdout.npz").exists()
