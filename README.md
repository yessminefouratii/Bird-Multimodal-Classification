# Bird Multimodal Classification

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

A comprehensive multimodal deep learning project for bird species classification using both visual and textual features from the CUB-200-2011 dataset.

## Overview

This project explores multimodal fusion techniques to classify bird species by combining image data with textual descriptions. The system compares unimodal approaches (image-only, text-only) against multimodal fusion strategies to demonstrate the value of integrating complementary information sources.

**Key Achievements:**
- **71.48% accuracy** on 150 bird species (test set)
- **Multimodal fusion** outperforms individual modalities
- **Zero-shot classification** on 50 unseen species using CLIP (69.11% accuracy)
- Interactive web application for real-time predictions

## Project Architecture

The project implements a systematic approach to multimodal classification:

```mermaid
graph TD
    A[CUB-200-2011 Dataset] --> B[Data Preprocessing]
    B --> C[Image Processing<br/>128×128 RGB]
    B --> D[Text Processing<br/>TF-IDF + GloVe]
    C --> E[Image Encoder<br/>MobileNetV3-Small]
    D --> F[Text Encoder<br/>MLP]
    E --> G[Multimodal Fusion]
    F --> G
    G --> H[Early Fusion F2<br/>71.48% accuracy]
    G --> I[Gated Fusion F3]
    G --> J[Late Fusion<br/>Grid Search]
    A --> K[CLIP Zero-Shot<br/>50 Unseen Species]
```

## Objectives

1. **Dataset Analysis**: Comprehensive audit and preprocessing of CUB-200-2011 dataset
2. **Unimodal Baselines**: Establish performance benchmarks for image-only and text-only models
3. **Multimodal Fusion**: Implement and compare multiple fusion strategies
4. **Zero-Shot Learning**: Evaluate generalization to unseen species using CLIP
5. **Deployment**: Build an interactive web application for inference

## Methodology

### Data Processing

The project uses a carefully preprocessed version of the CUB-200-2011 dataset:

- **11,787 bird images** (128×128 RGB, after duplicate removal)
- **117,870 textual descriptions** (10 descriptions per image)
- **200 species total**: 150 for supervised learning, 50 for zero-shot evaluation
- **Stratified split**: 70% train / 15% validation / 15% test

**Text representations:**
- TF-IDF vectorization (15,073-dimensional vocabulary)
- GloVe embeddings (50-dimensional pre-trained)

**Image preprocessing:**
- MobileNetV3-Small feature extraction
- Data augmentation (training only): random crops, horizontal flip, color jitter

### Fusion Strategies

| Strategy | Description | Validation F1 | Test Accuracy |
|----------|-------------|---------------|---------------|
| **Early Fusion (F2)** | Concatenate features before classification | **75.48%** | **71.48%** |
| Gated Fusion (F3) | Learnable gating mechanism | 67.87% | — |
| Late Fusion | Weighted ensemble of predictions | 73.79% | — |
| Image-only | MobileNetV3-Small baseline | 44.95% | 44.70% |
| Text-only (E2) | MLP on TF-IDF features | 69.58% | 68.70% |

**Winner**: Early Fusion (F2, seed 44) selected through validation performance and statistical testing (McNemar test).

## Technologies & Libraries

**Core Frameworks:**
- PyTorch 2.0+ (deep learning)
- scikit-learn 1.4+ (classical ML, preprocessing)
- Transformers 4.30+ (CLIP zero-shot)

**Data & Visualization:**
- NumPy, pandas (data manipulation)
- Matplotlib, Seaborn (visualization)
- Pillow (image processing)

**Application:**
- Streamlit (interactive web interface)
- Altair (charts)

## Project Structure

```
bird_multimodal_project/
│
├── data/
│   ├── raw/                        # Points to external archive
│   ├── processed/                  # Preprocessed data
│   │   ├── dataset_images.csv      # Image metadata
│   │   ├── dataset_captions.csv    # Text descriptions
│   │   ├── splits/                 # Train/val/test splits
│   │   ├── images/                 # Image configs
│   │   ├── text/                   # TF-IDF, GloVe features
│   │   └── metadata/               # Label mappings
│   └── reports/                    # Detailed analysis reports
│       ├── 01_audit_report.md
│       ├── 02_preprocessing_eda_report.md
│       ├── 03_model_training/
│       ├── 04_multimodal/
│       └── figures/                # EDA visualizations
│
├── src/
│   ├── config.py                   # Project configuration
│   ├── dataset_audit.py            # Phase 1: Dataset validation
│   ├── preprocess.py               # Phase 2: Preprocessing pipeline
│   ├── data_loader.py              # Data loading utilities
│   ├── transforms.py               # Image augmentations
│   ├── phase3/                     # Image-only models
│   ├── phase3_text/                # Text-only models
│   └── phase4/                     # Multimodal fusion
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_image_only.ipynb
│   ├── 04_text_only.ipynb
│   └── 05_multimodal.ipynb
│
├── models/                         # Trained model checkpoints
│
├── streamlit_app/                  # Web application
│   ├── app.py                      # Main app entry
│   ├── pages/                      # Multi-page interface
│   └── services/                   # Prediction pipeline
│
├── scripts/                        # Utility scripts
│
├── requirements.txt
└── README.md
```

## Dataset Description

**CUB-200-2011** (Caltech-UCSD Birds-200-2011) is a fine-grained visual categorization dataset featuring:

- 200 bird species from North America
- 11,788 images with bounding box annotations
- 10 textual descriptions per image (crowdsourced attributes)
- Official train/test split: 150 seen / 50 unseen species

**Dataset source**: The raw data is preprocessed and provided as PyTorch tensors with metadata files.

**Preprocessing highlights:**
- Removed 1 duplicate image pair (img_id 40339)
- Cleaned text descriptions (lowercase, punctuation removal)
- Generated TF-IDF and GloVe representations
- Computed image normalization statistics on training set only

## Installation & Requirements

### Prerequisites

- Python 3.10 or higher
- (Optional) CUDA-capable GPU for faster training

### Setup

1. Clone the repository:
```powershell
git clone https://github.com/yessminefouratii/Bird-Multimodal-Classification.git
cd Bird-Multimodal-Classification
```

2. Create and activate a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install PyTorch (CPU version):
```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For GPU support, visit [PyTorch's installation guide](https://pytorch.org/get-started/locally/).

4. Install dependencies:
```powershell
python -m pip install -r requirements.txt
```

### Dataset Setup

The project expects the raw dataset in `../archive (2)` relative to the project root. If your dataset is located elsewhere, set the environment variable:

```powershell
$env:BIRD_DATA_DIR = "path\to\your\dataset"
```

## How to Run the Project

### Phase 1: Dataset Audit

Validate dataset integrity and structure:
```powershell
python src/dataset_audit.py
```

### Phase 2: Preprocessing

Generate processed datasets, splits, and features:
```powershell
python src/preprocess.py
```

This creates:
- Stratified train/val/test splits
- TF-IDF matrices
- GloVe sequence embeddings
- EDA visualizations

### Phase 3: Train Unimodal Models

**Image-only model:**
```powershell
python src/phase3/run_image_only.py
```

**Text-only model:**
```powershell
python src/phase3_text/run_text_only.py
```

### Phase 4: Train Multimodal Fusion

```powershell
python src/phase4/train_multimodal.py
```

This trains all fusion strategies (F1, F2, F3) across multiple random seeds.

### Phase 5: Zero-Shot Evaluation (CLIP)

Evaluate on 50 unseen species:
```powershell
python scripts/phase5_zero_shot/run_clip_zero_shot.py
```

### Streamlit Application

Launch the interactive web interface:
```powershell
streamlit run streamlit_app/app.py
```

The app provides:
- Species prediction from image and/or text
- Confidence visualization
- Top-5 predictions
- Zero-shot classification demo

## Model Evaluation

### Supervised Learning Results (150 Species)

| Model | Test Accuracy | F1-Macro | Precision | Recall | Top-5 Acc |
|-------|--------------|----------|-----------|--------|-----------|
| Image-only | 44.70% | 44.40% | 48.46% | 45.07% | 72.69% |
| Text-only (E2) | 68.70% | 67.98% | 70.99% | 69.67% | 90.37% |
| **Multimodal (F2)** | **71.48%** | **70.71%** | **75.09%** | **70.38%** | **91.95%** |

**Statistical Significance**: McNemar's test confirms multimodal fusion significantly outperforms individual modalities (p < 0.05).

### Zero-Shot Results (50 Unseen Species)

| Approach | Test Accuracy | F1-Macro | Top-5 Accuracy |
|----------|---------------|----------|----------------|
| CLIP ViT-B/32 (ZS-2 prompt) | 69.11% | 67.41% | 95.33% |

Note: Zero-shot results are not directly comparable to supervised results due to different species sets.

### Key Findings

1. **Text is surprisingly powerful**: Text-only model achieves 68.70% accuracy, outperforming image-only (44.70%)
2. **Multimodal advantage**: Fusion improves by +2.78 percentage points over text-only
3. **Early fusion wins**: Simple concatenation (F2) outperforms complex gating (F3)
4. **CLIP generalization**: Strong zero-shot performance on unseen species (69.11%)

## Prediction / Inference

### Using Trained Models

```python
from src.phase4.fusion import load_fusion_model
import torch

# Load best model
model = load_fusion_model("models/phase4/fusion/f2/seed44.pt")
model.eval()

# Prepare features (image_features: 1280-dim, text_features: 15073-dim)
with torch.no_grad():
    logits = model(image_features, text_features)
    pred_class = logits.argmax(dim=1)
```

### Via Streamlit App

Upload an image and optionally provide a text description to get:
- Predicted species with confidence
- Top-5 alternative predictions
- Visualization of prediction distribution

## Future Improvements

**Model Architecture:**
- Experiment with larger backbones (ResNet50, EfficientNet)
- Implement attention-based fusion mechanisms
- Fine-tune vision transformers (ViT, Swin)

**Data:**
- Increase image resolution (256×256)
- Leverage bounding boxes for focused attention
- Augment with external bird datasets

**Training:**
- Implement curriculum learning
- Add label smoothing and mixup augmentation
- Multi-task learning with attribute prediction

**Deployment:**
- Optimize model for mobile inference (quantization)
- Build REST API for integration
- Add explainability features (Grad-CAM, attention maps)

## Limitations

- **Resolution**: 128×128 images may lose fine-grained details
- **Text quality**: Crowdsourced descriptions are noisy and sometimes generic
- **Class imbalance**: Minor (44-60 images/species), but could be addressed
- **Computational**: Training performed on CPU (GPU would significantly accelerate)
- **Generalization**: Zero-shot evaluation shows promise but requires further validation

## Documentation

Comprehensive documentation is available in `data/reports/08_complete_project_documentation/`:

- `00_MASTER_PROJECT_DOCUMENTATION.md` - Complete project overview
- `01_project_overview.md` - Problem statement and objectives
- `02_dataset_and_preprocessing.md` - Data processing details
- `03_phase3_unimodal.md` - Unimodal model analysis
- `04_phase4_multimodal.md` - Fusion strategies and selection
- `05_final_test_and_error_analysis.md` - Test results and error analysis
- `06_phase5_zero_shot_clip.md` - Zero-shot evaluation
- `07_streamlit_application.md` - Application documentation

## Citation

If you use this project or the CUB-200-2011 dataset, please cite:

```bibtex
@techreport{CUB-200-2011,
  author = {Wah, C. and Branson, S. and Welinder, P. and Perona, P. and Belongie, S.},
  title = {{The Caltech-UCSD Birds-200-2011 Dataset}},
  year = {2011},
  institution = {California Institute of Technology},
  number = {CNS-TR-2011-001}
}
```

## Author

**Yessmine Fourati**  
Master Data Science and Engineering  
Academic Year: 2026-2027

*Project: Massive Data Mining*

---

**Note**: This project was developed for academic purposes as part of a graduate program in Data Science and Engineering. All trained models and results are reproducible using the provided code and instructions.
