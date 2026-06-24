"""Contract tests — fail against the starter stubs; make them pass.

Offline + lightweight on purpose: only numpy/pandas, no torch, no network.
They pin down the data handling (reshape, normalise, stratified split) that
must be correct before any CNN can train.
"""
import numpy as np
import pandas as pd
from image_clf.data import load_images, normalise, train_val_split

N_PIXELS = 256  # 16 * 16


def _toy_csv(path, per_class=10):
    """Tiny shapes-like CSV: 2 classes, flat 256-pixel rows + a label."""
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(per_class):
        rows.append({**{f"pixel_{j}": int(rng.integers(0, 256)) for j in range(N_PIXELS)},
                     "label": "blob"})
        rows.append({**{f"pixel_{j}": int(rng.integers(0, 256)) for j in range(N_PIXELS)},
                     "label": "diagonal"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_images_reshapes_to_image_tensor(tmp_path):
    p = tmp_path / "shapes.csv"
    _toy_csv(p, per_class=6)
    X, y, classes = load_images(str(p))
    assert X.shape == (12, 1, 16, 16)          # N, channels, H, W
    assert len(y) == 12 and set(np.unique(y)) <= set(range(len(classes)))


def test_normalise_scales_pixels_to_unit_range():
    X = np.array([[[[0, 255], [128, 64]]]], dtype="float32")  # (1,1,2,2)
    Xn = normalise(X)
    assert Xn.shape == X.shape
    assert Xn.min() >= 0.0 and Xn.max() <= 1.0
    assert np.isclose(Xn.max(), 1.0)           # 255 maps to 1.0


def test_train_val_split_is_stratified_with_no_overlap(tmp_path):
    p = tmp_path / "shapes.csv"
    _toy_csv(p, per_class=10)                   # 20 rows, 2 balanced classes
    X, y, _ = load_images(str(p))
    Xtr, Xval, ytr, yval = train_val_split(X, y, val_frac=0.2, seed=42)
    assert len(Xtr) == len(ytr) and len(Xval) == len(yval)
    assert len(ytr) + len(yval) == len(y)      # partition, no rows lost
    assert set(np.unique(yval)) == set(np.unique(y))  # every class in val (stratified)
    # No overlap: flattened rows in val must not appear in train.
    tr_rows = {Xtr[i].tobytes() for i in range(len(Xtr))}
    val_rows = {Xval[i].tobytes() for i in range(len(Xval))}
    assert tr_rows.isdisjoint(val_rows)
