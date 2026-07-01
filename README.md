# Deepfake Face Detection Using Transfer Learning

A binary image classifier that tells **real faces from deepfakes**, comparing a
from-scratch CNN against two transfer-learning backbones — ResNet18 and ViT-B/16 — and
shipping the best model as an interactive Gradio app.

**Best model — ResNet18: 99.7% test accuracy · F1 0.997**

---

## Problem

Deepfakes are increasingly convincing. This project trains and compares image classifiers
that separate genuine faces from generated ones, and quantifies how much transfer learning
improves on a plain CNN baseline.

## Dataset

- Kaggle **deepfake-vs-real-20k** (`prithivsakthiur/deepfake-vs-real-20k`)
- 19,219 images total — Real: 9,643 · Deepfake: 9,576
- A balanced half of the data was used for efficient training:
  Train 6,726 · Validation 1,441 · Test 1,442

## Approach

1. Data loading, exploration and class-balance checks
2. Training augmentation (flips, rotations, colour jitter) + standard eval transforms
3. Reproducible train/val/test splits with an explicit data-leakage check
4. Three models trained and evaluated on identical splits:
   - Baseline CNN (built from scratch)
   - ResNet18 (transfer learning + fine-tuning)
   - ViT-B/16 (Vision Transformer, transfer learning)
5. Evaluation via accuracy, precision, recall, F1 and confusion matrices
6. Deployment as a **Gradio** app for interactive testing

## Results (test set — 1,442 images)

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|----:|
| Baseline CNN | 90.8% | 0.910 | 0.908 | 0.908 |
| **ResNet18** | **99.7%** | **0.997** | **0.997** | **0.997** |
| ViT-B/16 | 99.0% | 0.990 | 0.990 | 0.990 |

ResNet18's confusion matrix was near-perfect — only 4 misclassifications across 1,442 test
images. Transfer learning lifted accuracy by roughly **+9 points** over the CNN baseline.

## Key takeaways

- Transfer learning massively outperforms a from-scratch CNN on a modest image budget.
- ResNet18 edged out ViT-B/16 here, at a fraction of the training cost.
- A clean split + leakage check matters: the near-perfect scores hold up because train,
  validation and test never overlap.

## Tech stack

Python · PyTorch · torchvision · scikit-learn · Gradio · Matplotlib · NumPy · Pillow · kagglehub

## Run it

```bash
pip install -r requirements.txt
jupyter notebook deepfake_detection_transfer_learning.ipynb
```

Best run on a GPU (Google Colab works well). The final cell launches a Gradio interface
for uploading and testing your own images.

---

*Built by [Shriyash Prabhakaran](https://github.com/ShriyashPrabhakaran) — MSc Data Science, Manchester Metropolitan University.*
