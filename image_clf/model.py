"""
The CNN + training/evaluation. This module uses PyTorch; it is imported by
train.py, not by the offline data tests. Keep the conv stack small — the images
are only 16x16 and the four classes are visually distinct.
"""
from __future__ import annotations


def build_model(n_classes: int = 4):
    """Build and return a small CNN (an nn.Module).

    TODO: a couple of Conv2d + activation + pooling blocks over a (1, 16, 16)
    input, then flatten into a linear head producing `n_classes` logits.
    """
    raise NotImplementedError("Implement build_model")


def train_model(model, X_train, y_train, epochs: int = 10):
    """Train the model with cross-entropy loss and an optimiser.

    TODO: build tensors/DataLoaders, run the training loop for `epochs`,
    and return the trained model. Watch train (and ideally val) loss.
    """
    raise NotImplementedError("Implement train_model")


def evaluate(model, X_val, y_val, classes) -> dict:
    """Evaluate on the held-out set.

    TODO: return a dict with at least
      {"accuracy": float, "per_class": {class_name: acc}, "confusion": <matrix>}
    Put the model in eval mode and disable gradients for inference.
    """
    raise NotImplementedError("Implement evaluate")
