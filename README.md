# Brain Tumor MRI Classification

<p align="center">
  <img src="https://img.shields.io/badge/Accuracy-94.44%25-brightgreen?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.18.1-orange?style=for-the-badge&logo=tensorflow" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/Model-ResNet50-purple?style=for-the-badge" alt="ResNet50"/>
</p>

<p align="center">
  <a href="https://github.com/adilzahoor2812/brain-tumor-mri-classification">
    <img src="https://img.shields.io/badge/GitHub-adilzahoor2812-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
</p>

<p align="center">
  <b>Deep learning system that classifies brain MRI scans into four categories using ResNet50 transfer learning.</b>
</p>

<p align="center">
  <a href="#results">Results</a> •
  <a href="#graphs--visualizations">Graphs</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#architecture">Architecture</a>
</p>

---

## Overview

This project builds a **Convolutional Neural Network** using **ResNet50** to automatically classify brain MRI scans. Trained on **7,200 images** from the Kaggle Brain Tumor MRI Dataset, the model achieves **94.44% test accuracy**.

| Class | Description |
|-------|-------------|
| **Glioma** | Aggressive tumor arising from glial cells |
| **Meningioma** | Tumor forming on brain coverings, often benign |
| **Pituitary** | Tumor in the pituitary gland |
| **No Tumor** | Healthy brain scan |

---

## Results

### Key Metrics

<p align="center">

| Metric | Value |
|:-------|:-----:|
| **Overall Test Accuracy** | **94.44%** |
| Test Loss | 0.4087 |
| Best Validation Accuracy | 97.32% |
| Correct Predictions | **1,511 / 1,600** |
| Training Epochs | 16 (Early Stopping at epoch 11) |
| Hardware | Apple M3 Pro — TensorFlow Metal GPU |

</p>

### Results Dashboard

<p align="center">
  <img src="models/results_dashboard.png" alt="Results Dashboard" width="95%"/>
</p>

<p align="center"><i>Complete results overview — accuracy, loss curves, confusion matrix, and per-class metrics</i></p>

---

## Graphs & Visualizations

### Training & Validation Curves

<p align="center">
  <img src="models/training_curves.png" alt="Training Curves" width="90%"/>
</p>

| Observation | Detail |
|-------------|--------|
| Training Accuracy | Reached ~99% by epoch 4 |
| Validation Accuracy | Jumped from 25% → 97% between epochs 4–9 |
| Early Stopping | Triggered at epoch 16, restored best weights from epoch 11 |
| Overfitting Control | Validation loss stabilized after epoch 9 |

---

### Confusion Matrix

<p align="center">
  <img src="models/confusion_matrix.png" alt="Confusion Matrix" width="65%"/>
</p>

| Actual Class | Correct | Misclassified As |
|:-------------|:-------:|:-----------------|
| Glioma | 329 / 400 | 37 → meningioma, 31 → notumor |
| Meningioma | 384 / 400 | 5 → glioma, 5 → notumor, 6 → pituitary |
| No Tumor | **400 / 400** | Perfect — zero errors |
| Pituitary | 398 / 400 | 2 → glioma |

---

### Per-Class Performance

<p align="center">
  <img src="models/class_metrics.png" alt="Class Metrics" width="48%"/>
  &nbsp;&nbsp;
  <img src="models/class_accuracy.png" alt="Class Accuracy" width="48%"/>
</p>

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| Glioma | 0.98 | 0.82 | 0.89 | 400 |
| Meningioma | 0.91 | 0.96 | 0.94 | 400 |
| No Tumor | 0.92 | 1.00 | 0.96 | 400 |
| Pituitary | 0.98 | 0.99 | 0.99 | 400 |
| **Overall** | **0.95** | **0.94** | **0.94** | **1600** |

**Highlights:**
- **No Tumor** — 100% recall, zero false negatives
- **Pituitary** — 99% recall, highest F1-score (0.99)
- **Glioma** — hardest class, 82% recall (most room for improvement)

---

### Sample MRI Images

<p align="center">
  <img src="models/sample_mri_images.png" alt="Sample MRI Images" width="90%"/>
</p>

<p align="center"><i>Preprocessed test images after OpenCV filtering and bone colormap — one row per class</i></p>

---

## Dataset

Source: [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by **Masoud Nickparvar**

| Split | Images | Per Class |
|-------|--------|-----------|
| Training | 5,600 | 1,400 each |
| Testing | 1,600 | 400 each |
| **Total** | **7,200** | 4 balanced classes |

```
dataset/
├── Training/
│   ├── glioma/       (1,400 images)
│   ├── meningioma/   (1,400 images)
│   ├── notumor/      (1,400 images)
│   └── pituitary/    (1,400 images)
└── Testing/
    ├── glioma/       (400 images)
    ├── meningioma/   (400 images)
    ├── notumor/      (400 images)
    └── pituitary/    (400 images)
```

> Dataset not included in repo due to size. [Download from Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and extract to `dataset/`.

---

## Project Structure

```
Brain-Tumor-MRI/
├── brain_tumor_classification.ipynb   # Main notebook
├── train_model.py                     # Training script
├── predict.py                         # Single-image prediction
├── data_utils.py                      # Data loading & preprocessing
├── preprocessing.py                   # Optional brain cropping
├── requirements.txt
├── models/
│   ├── results_dashboard.png          # Full results overview
│   ├── training_curves.png            # Loss & accuracy plots
│   ├── confusion_matrix.png           # Test set confusion matrix
│   ├── class_metrics.png              # Precision / Recall / F1 chart
│   ├── class_accuracy.png             # Per-class accuracy chart
│   ├── sample_mri_images.png          # Sample MRI previews
│   ├── best_model.keras               # Best saved model (not in repo)
│   └── final_model.keras              # Final model (not in repo)
└── dataset/                           # Download separately
```

---

## Installation

```bash
git clone https://github.com/adilzahoor2812/brain-tumor-mri-classification.git
cd brain-tumor-mri-classification

python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and place it in `dataset/`.

---

## Usage

### Train

```bash
# Notebook
jupyter notebook brain_tumor_classification.ipynb

# Or command line
python train_model.py
```

### Predict

```bash
python predict.py "dataset/Testing/glioma/Te-gl_1.jpg"
```

```
Image: dataset/Testing/glioma/Te-gl_1.jpg
Prediction: glioma
Confidence: 96.42%
```

---

## Architecture

```mermaid
flowchart LR
    A[MRI Image] --> B[OpenCV<br/>Preprocessing]
    B --> C[Data<br/>Augmentation]
    C --> D[ResNet50<br/>Transfer Learning]
    D --> E[Global Avg Pool]
    E --> F[Dropout 0.4]
    F --> G[Softmax<br/>4 Classes]
```

| Component | Detail |
|-----------|--------|
| Base Model | ResNet50 (ImageNet weights) |
| Input Size | 200 × 200 × 3 |
| Optimizer | Adam (lr = 0.0001) |
| Loss | Categorical Crossentropy |
| Batch Size | 32 |
| Callbacks | EarlyStopping · ReduceLROnPlateau · ModelCheckpoint |

**Preprocessing:** Grayscale → Bilateral Filter → Bone Colormap → Resize → Normalize

---

## Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square"/>
  <img src="https://img.shields.io/badge/Seaborn-444876?style=flat-square"/>
</p>

---

## References

- [Brain Tumor MRI Dataset — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- [Original Project — Masoud Nickparvar](https://github.com/masoudnick/Brain-Tumor-MRI-Classification)
- [ResNet Paper (2015)](https://arxiv.org/abs/1512.03385)

---

## Disclaimer

This project is for **educational and research purposes only**. Not intended for clinical diagnosis. Always consult qualified medical professionals.

---

<p align="center">
  <b>94.44% Accuracy · ResNet50 · 7,200 MRI Images · 4 Classes</b>
</p>

<p align="center">If you found this helpful, give it a ⭐</p>
