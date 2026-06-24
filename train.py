"""
End-to-end training run:  python train.py
Wires the image_clf/ functions together, prints overall + per-class accuracy,
and saves the trained model.
"""
import torch

from image_clf.data import load_images, normalise, train_val_split
from image_clf.model import build_model, train_model, evaluate


def main() -> None:
    X, y, classes = load_images("data/shapes.csv")
    X = normalise(X)
    X_train, X_val, y_train, y_val = train_val_split(X, y, val_frac=0.2, seed=42)

    model = build_model(n_classes=len(classes))
    model = train_model(model, X_train, y_train, epochs=10)

    metrics = evaluate(model, X_val, y_val, classes)
    print(f"Accuracy: {metrics['accuracy']:.3f}  (chance = {1/len(classes):.2f})")
    print("\nPer-class accuracy:")
    for cls, acc in metrics["per_class"].items():
        print(f"  {cls:<20} {acc:.3f}")
    print("\nConfusion matrix:")
    print(metrics["confusion"])

    torch.save(model.state_dict(), "image_clf_model.pt")
    print("\nSaved image_clf_model.pt")


if __name__ == "__main__":
    main()
