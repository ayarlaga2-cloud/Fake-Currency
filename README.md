# 💵🔍 Fake Currency Detection using Deep Learning 🧠📄

## 📌 Overview

A deep-learning solution that detects counterfeit Indian currency note images using
Convolutional Neural Networks (CNNs). The system classifies a note image as **real** or
**fake** — a binary image-classification task with applications in banking, retail, ATMs,
and cash-validation tooling.

> This repository contains both the **original** notebook and an **optimized** rewrite.
> If you just want the best version, open **`Fake Currency Prediction (Optimized).ipynb`**.

---

## 📁 Project structure

| File | What it is |
|------|------------|
| **`Fake Currency Prediction (Optimized).ipynb`** | ✅ The optimized, bug-fixed pipeline (transfer learning, proper splits, full metrics) |
| `Fake Currency Prediction.ipynb` | The original notebook, kept for reference |
| `Dataset Path.py` | Robust dataset-path resolver (Colab / Kaggle / local) |
| `OPTIMIZATION_NOTES.md` | Every issue found in the original and how it was fixed |
| `requirements.txt` | Python dependencies |

---

## 📦 Dataset

Real and fake Indian currency note images, organized for binary classification:

```
<DATASET_ROOT>/
    train/
        fake/   *.jpg ...
        real/   *.jpg ...
    test/
        fake/   *.jpg ...
        real/   *.jpg ...
```

**Counts in this dataset:** train → fake 128 / real 120 (248); test → fake 59 / real 48 (107).

### 🔎 Getting the dataset path

You normally don't hard-code anything. Run:

```bash
python "Dataset Path.py"
```

It searches, in order: a manual override → a folder already on disk → a local `.zip`
(e.g. Colab's `/content/archive.zip`) → Kaggle via `kagglehub`
(`jayaprakashpondy/indian-currency-dataset`), then auto-detects the folder containing
`train/` and `test/` and prints the resolved paths. The optimized notebook uses the same
logic in its first cells, so it runs unchanged on Colab, Kaggle, or a local machine.

---

## 🧠 Model (optimized pipeline)

- **Backbone:** `MobileNetV2` pretrained on ImageNet (transfer learning)
- **Head:** `GlobalAveragePooling2D → Dropout → Dense(128, relu) → Dropout → Dense(1, sigmoid)`
- **Two-phase training:** train the head with the base frozen, then fine-tune the top
  ~30 base layers at a low learning rate (`1e-5`)
- **Input:** RGB images resized to **224×224**, preprocessed with `mobilenet_v2.preprocess_input`
- **Regularization:** Dropout + data augmentation (no destructive in-place resizing)
- **Imbalance handling:** `class_weight` computed from the training subset
- **Callbacks:** `EarlyStopping`, `ModelCheckpoint` (saves best `.keras`), `ReduceLROnPlateau`

---

## 📊 Evaluation

The optimized notebook evaluates on a **genuinely held-out test set** (the original
incorrectly used the test set as its validation set) and reports:

- Accuracy and loss
- **Confusion matrix**
- **Precision / Recall / F1** per class
- **ROC-AUC** and ROC curve

### Original model's actual result (for reference)

The original from-scratch CNN reached **Test Accuracy ≈ 71.0%** / **Loss ≈ 0.49**.

> ⚠️ A previous version of this README claimed 87.5% accuracy / 0.280 loss. That did not
> match the notebook's own output and has been corrected. The optimized pipeline is
> expected to improve on the real ~71% baseline; re-run the optimized notebook to record
> your own trustworthy numbers.

---

## ▶️ How to run

1. Install dependencies: `pip install -r requirements.txt`
2. Make the dataset available (local folder, zip, or Kaggle — see above).
3. Open **`Fake Currency Prediction (Optimized).ipynb`** and run all cells.

---

## 🔧 What was optimized

See **`OPTIMIZATION_NOTES.md`** for the full list. Highlights: fixed the `num_classes`
bug, removed destructive image overwriting, added a real train/val/test split, switched to
transfer learning, added callbacks + class weights, and added proper evaluation metrics.
