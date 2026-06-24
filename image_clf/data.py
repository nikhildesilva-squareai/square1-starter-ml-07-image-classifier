"""
Data utilities — torch-free on purpose (numpy/pandas only) so the contract
tests run fully offline. These turn the flattened-pixel CSV into image arrays
ready to hand to a CNN. Tests define the contract.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

IMG_SIZE = 16
N_PIXELS = IMG_SIZE * IMG_SIZE  # 256


def load_images(path: str) -> tuple:
    """Load the shapes CSV into image arrays and integer labels.

    TODO:
      - read the CSV; the pixel columns are `pixel_0`..`pixel_255` (row-major)
      - reshape each row's 256 pixels into an image of shape (1, 16, 16)
      - return (X, y, classes) where
          X       : float32 array of shape (N, 1, 16, 16), raw 0-255 pixels
          y       : int array of shape (N,), each entry the index of its class
          classes : list[str] mapping label index -> label name (sorted, stable)
    """
    raise NotImplementedError("Implement load_images")


def normalise(X: np.ndarray) -> np.ndarray:
    """Scale raw 0-255 pixel values into [0, 1].

    Input/output shape are identical (N, 1, 16, 16); only the values change.
    Return a float array with min >= 0.0 and max <= 1.0.
    """
    raise NotImplementedError("Implement normalise")


def train_val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.2,
                    seed: int = 42) -> tuple:
    """Stratified train/validation split.

    TODO: split X, y into (X_train, X_val, y_train, y_val) such that
      - each class keeps roughly `val_frac` of its rows in validation
      - the split is reproducible for a given `seed`
      - train and validation share NO rows (no overlap)
    Return (X_train, X_val, y_train, y_val) with matching first dimensions.
    """
    raise NotImplementedError("Implement train_val_split")
