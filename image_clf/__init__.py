"""Image Classifier (CNN) — Square 1 AI starter.

`data` is torch-free (numpy/pandas only) so the contract tests run offline.
The CNN lives in `model` and is imported by `train.py`, not at package import
time — that keeps `import image_clf.data` working without torch installed.
"""
from .data import load_images, normalise, train_val_split

__all__ = ["load_images", "normalise", "train_val_split"]
