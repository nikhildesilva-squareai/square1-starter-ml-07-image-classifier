# Image Classifier (CNN) — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Machine Learning · Project 7.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

To run the commands below, copy the files into `data/` (`mkdir -p data && cp -r dataset/* data/`) or point the commands straight at `dataset/`.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Image Classifier (CNN) — starter

Starter for Square 1 AI **Machine Learning · Project 7**. Train a small CNN to classify tiny 16×16 grayscale images into 4 shape classes.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download `shapes.csv` from your project page (Resources → Dataset) into `data/`.

## Your task
Three tests define the data contract — they fail until you implement the stubs in `image_clf/data.py`:
```bash
pytest -q
python train.py
```
The tests run fully offline with only numpy/pandas (no torch, no network). They cover the
three things you have to get right before any model can train:
`load_images` (flattened 256-vectors → `(N, 1, 16, 16)` + integer labels) →
`normalise` (pixels → `[0, 1]`) → `train_val_split` (stratified, matching shapes, no overlap).

Then build the CNN in `image_clf/model.py` (`Conv2d` + pooling + a linear head over the 4
classes), wire up the training loop in `train.py`, and report **overall + per-class accuracy
with a confusion matrix**. The four classes are visually distinct, so a small CNN learns them
comfortably — note that ~2% of rows are mislabelled, so honest accuracy is high but not 100%.

Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
