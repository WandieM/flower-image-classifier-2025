# 🌸 Flower Image Classifier — Part 1

**AI Programming with Python Nanodegree Project**  
*Built using PyTorch and a fine-tuned ResNet-34 model*

---

## Overview

This project trains a deep learning image classifier to identify **102 species of flowers** from photos. It was built as Part 1 of the AI Programming with Python Nanodegree, using transfer learning with a pretrained ResNet-34 backbone and a custom fully connected classifier head.

The final model achieves **~91% test accuracy** on the Oxford 102 Flower Dataset.

---

## Project Structure

```
flower-classifier/
│
├── flower_classifier.ipynb   # Main Jupyter notebook (training + evaluation)
├── cat_to_name.json          # Mapping of category indices to flower names
├── README.md                 # You are here
│
└── flowers/                  # Dataset directory (not tracked in git)
    ├── train/
    ├── valid/
    └── test/
```

---

## What the Notebook Does

| Section | Description |
|---|---|
| Dataset Setup | Downloads and organises the Oxford 102 Flower Dataset |
| Category Mapping | Creates `cat_to_name.json` with all 102 flower names |
| Data Loading | Sets up PyTorch `DataLoader` with augmentation transforms |
| Model Architecture | Fine-tunes ResNet-34 with a custom 3-layer FC classifier head |
| Training | Trains with Adam optimiser, CrossEntropyLoss, and a scheduler |
| Evaluation | Tests model on held-out test set (91.02% accuracy) |
| Checkpoint | Saves model state and class-to-index mapping for inference |

---

## Model Architecture

- **Backbone:** ResNet-34 (pretrained on ImageNet, feature layers frozen)
- **Classifier head:**
  ```
  Linear(512 → 512) → ReLU
  Linear(512 → 256) → ReLU
  Linear(256 → 102)
  ```
- **Optimiser:** Adam
- **Loss:** CrossEntropyLoss
- **Scheduler:** StepLR

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | **91.02%** |
| Number of Classes | 102 |
| Model | ResNet-34 |

---

## Getting Started

### Prerequisites

```bash
pip install torch torchvision Pillow numpy matplotlib
```

### Running the Notebook

1. Clone this repository
2. Open `flower_classifier.ipynb` in Jupyter or VS Code
3. Run all cells in order — the first two cells will automatically download the flower dataset

> **Note:** The first two setup cells download the Oxford 102 Flower Dataset and generate `cat_to_name.json`. Do not modify them.

---

## Dataset

- **Oxford 102 Flower Dataset** — 102 flower categories, ~8,189 images
- Automatically downloaded in the notebook via the setup cells
- Not committed to this repository (see `.gitignore`)

---

## Author

**Ongiwe Mahlangu**  
*Date Created: 9 February 2025*  
*Revised: 10 February 2025*

---

## Acknowledgements

Dataset setup code adapted from a Colab notebook by **Abhishek Mann** (AWS Mentor).
