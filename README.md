# Brain Tumor MRI Classification with a CNN

A convolutional neural network that classifies brain MRI scans into four categories: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**. The project covers the full workflow: data exploration, cleaning (including duplicate and leakage checks), a baseline CNN, error analysis, and two controlled experiments.

## Results

| Model | Test Accuracy | Macro F1 | Glioma Recall |
|---|---|---|---|
| Baseline CNN | 0.91 | 0.91 | 0.76 |
| + Light data augmentation | 0.91 | 0.91 | 0.82 |
| + BatchNormalization | 0.81 | 0.80 | 0.64 |

All numbers are measured on the held-out test set (1,584 images).

**Baseline per-class performance**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| glioma | 0.96 | 0.76 | 0.85 |
| meningioma | 0.86 | 0.91 | 0.89 |
| notumor | 0.88 | 0.99 | 0.93 |
| pituitary | 0.98 | 0.98 | 0.98 |

## Key Findings

- **Glioma is the hardest class.** The baseline misses about a quarter of glioma cases, mostly confusing them with other classes. This matters most in a medical setting, where missed tumors are the costly error.
- **Light augmentation helps where it counts.** Accuracy stayed at 0.91, but glioma recall improved from 0.76 to 0.82 using only horizontal flips, ±5% rotation, and ±5% zoom.
- **BatchNormalization hurt in this setup.** Validation accuracy was unstable across epochs and test accuracy dropped to 0.81, so it was not adopted.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle (7,200 images, four classes, with separate `Training` and `Testing` folders).

Cleaning steps and outcomes:

- No corrupted images found.
- **187 exact duplicates** removed (detected via MD5 hashing), leaving **7,013 unique images**.
- Verified that **no duplicates cross the Training/Testing boundary**, so there is no train-test leakage.
- Images vary widely in size (447 distinct sizes) and color mode, so all are converted to grayscale and resized.

## Method

1. **Preprocessing:** grayscale conversion, resize to 128×128, pixel values scaled to [0, 1].
2. **Splits:** 15% of the training data is held out as a stratified validation set (4,614 train / 815 validation). The test set (1,584 images) is never used during training or model selection.
3. **Input pipeline:** `tf.data` with shuffling, batching (32), and prefetching.

### Baseline Architecture

```
Input (128×128×1)
→ Conv2D(32) → MaxPool
→ Conv2D(64) → MaxPool
→ Conv2D(128) → MaxPool
→ Flatten → Dense(128) → Dropout(0.5) → Dense(4, softmax)
```

Trained with Adam and sparse categorical cross-entropy. Early stopping on validation loss (patience 7, best weights restored).

## Experiments

Each experiment changes one thing relative to the baseline so its effect can be isolated.

| Experiment | Change | Outcome |
|---|---|---|
| 1 | Light MRI-safe data augmentation | Better glioma recall, same overall accuracy |
| 2 | BatchNormalization after each Conv layer | Unstable training, lower accuracy |

## Tech Stack

Python, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib, Pillow, KaggleHub

## How to Run

1. Open `brain-tumor-mri-classification-cnn.ipynb` in Google Colab or Jupyter.
2. Run all cells. The dataset downloads automatically through `kagglehub`.

```bash
pip install tensorflow scikit-learn pandas matplotlib pillow kagglehub
```

## Future Work

- Transfer learning with a pretrained backbone (e.g., ResNet, EfficientNet) at higher resolution.
- Class-weighted loss or targeted augmentation to further improve glioma recall.
- Grad-CAM visualizations to check that the model focuses on the tumor region.
- Cross-validation for more reliable performance estimates.

## Disclaimer

This project is for educational purposes only and is not a medical diagnostic tool.
