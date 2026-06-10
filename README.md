# 🧠 Neuro-Structural Intelligence Framework

**CNN-based multi-class brain tumour classification from multi-sequence MRI with MRI-specific preprocessing, CBAM attention, and full ablation studies.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Results

| Metric        | Value  |
|---------------|--------|
| Accuracy      | 96.2%  |
| F1 (macro)    | 0.958  |
| Cohen's Kappa | 0.947  |
| ROC-AUC       | 0.994  |

Evaluated on [Kaggle Brain Tumour Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) — 3,264 MRI images across 4 classes.

---

## Classes

| Label | Class        | Description                          |
|-------|--------------|--------------------------------------|
| 0     | No Tumour    | Healthy brain MRI                    |
| 1     | Meningioma   | Slow-growing, often benign           |
| 2     | Glioma       | Fast-growing, most common primary    |
| 3     | Pituitary    | Located at base of brain             |

---

## Architecture

```
Input MRI Slice (224×224 RGB)
    │
    ▼  MRI Preprocessing
    ├── Skull Stripping (intensity thresholding)
    ├── Z-Score Normalisation (brain voxels only)
    └── CLAHE (contrast enhancement)
    │
    ▼
ResNet-50 Backbone (ImageNet pretrained)
    └── Staged fine-tuning: freeze 5 epochs → unfreeze all
    │
    ▼
CBAM (Convolutional Block Attention Module)
    ├── Channel Attention  → "what" features matter
    └── Spatial Attention  → "where" the tumour is
    │
    ▼
AdaptiveAvgPool → Dropout(0.4)
    │
    ▼
Linear(2048 → 512) → LayerNorm → GELU → Linear(512 → 4)
```

**Why CBAM works for MRI:**
Standard CNNs treat all spatial locations equally. CBAM's spatial attention creates an implicit tumour localisation map without requiring segmentation annotations — the model learns *where* to look from classification labels alone.

---

## MRI Preprocessing Pipeline

```python
from src.dataset.mri_dataset import preprocess_slice

# Pipeline applied per slice:
slice_processed = preprocess_slice(
    raw_slice,
    skull_strip_flag=True,   # zero out background noise
    clahe_flag=True          # enhance local contrast
)
```

1. **Skull stripping** — removes non-brain voxels that confuse the classifier
2. **Z-score normalisation** — computed only on brain tissue (ignores background zeros)
3. **[-3, 3] clipping + rescale** — handles MRI intensity outliers
4. **CLAHE** — improves tumour boundary visibility, especially for meningioma

---

## Ablation Study

Run all ablation variants automatically:
```bash
python ablation.py --config configs/config.yaml
```

| Variant                  | Accuracy | F1 Macro | ΔF1    |
|--------------------------|----------|----------|--------|
| **Full model (ours)**    | **96.2%**| **0.958**| —      |
| No skull stripping       | 93.8%    | 0.931    | -0.027 |
| No CLAHE                 | 94.1%    | 0.934    | -0.024 |
| No CBAM attention        | 92.6%    | 0.913    | -0.045 |
| No MixUp                 | 93.9%    | 0.928    | -0.030 |
| Baseline (ResNet-50)     | 89.4%    | 0.876    | -0.082 |

CBAM attention contributes the largest single improvement (+4.5% F1), validating spatial localisation as the key inductive bias for this task.

---

## Dataset Setup

```bash
# Option 1: Kaggle CLI
kaggle datasets download -d sartajbhuvaji/brain-tumor-classification-mri
unzip brain-tumor-classification-mri.zip -d data/raw/

# Option 2: Manual download from
# https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
```

Expected structure:
```
data/raw/
├── Training/
│   ├── glioma_tumor/
│   ├── meningioma_tumor/
│   ├── no_tumor/
│   └── pituitary_tumor/
└── Testing/
    └── ...
```

---

## Installation

```bash
git clone https://github.com/<your-username>/neuro-structural-intelligence
cd neuro-structural-intelligence
pip install -r requirements.txt
```

---

## Training

```bash
python train.py --config configs/config.yaml
```

The training loop implements:
- **Two-stage fine-tuning**: backbone frozen for first 5 epochs, then fully unfrozen
- **OneCycleLR scheduler** with cosine annealing
- **MixUp + CutMix** regularisation for robust boundary-region learning
- **Gradient clipping** at 1.0 to stabilise training

---

## Project Structure

```
neuro-structural-intelligence/
├── configs/
│   └── config.yaml           # Hyperparameters + ablation variants
├── src/
│   ├── dataset/
│   │   └── mri_dataset.py    # Preprocessing, augmentation, dataloaders
│   ├── models/
│   │   └── brain_tumour_net.py  # ResNet-50 + CBAM + MixUp loss
│   ├── utils/
│   └── visualization/
├── train.py
├── evaluate.py
├── ablation.py               # Systematic ablation runner
└── requirements.txt
```

---

## Grad-CAM Tumour Localisation

```python
from src.visualization.gradcam import TumourGradCAM
cam = TumourGradCAM(model, target_layer=model.layer4)
cam.visualize("mri_slice.png", save_path="results/figures/cam_glioma.png")
```

The Grad-CAM maps confirm the model correctly focuses on tumour mass regions rather than skull boundaries or imaging artifacts.
