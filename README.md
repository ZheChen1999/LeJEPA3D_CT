# AI-PACS: A Self-Supervised 3D Visualization Platform for Radiolucent Foreign Body Aspiration

[![Paper](https://img.shields.io/badge/npj_Digital_Medicine-v12-blue)](https://doi.org/10.1038/s41746-025-00647-x) 
[![GitHub](https://img.shields.io/badge/GitHub-LeJEPA3D_CT-181717?logo=github)](https://github.com/ZheChen1999/LeJEPA3D_CT)
[![License: CC BY](https://img.shields.io/badge/License-CC_BY-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

**AI-PACS** is a self-supervised 3D anomaly detection and visualization platform specifically designed to identify occult **radiolucent foreign body aspiration (FBA)** in adult CT scans. By introducing the **LeJEPA** (Lean Joint-Embedding Predictive Architecture) and **SIGReg** (Sketched Isotropic Gaussian Regularization) techniques, this project transforms foreign body detection from a traditional "black-box" classification into precise 3D spatial anatomical localization.

## 📺 Demo & Visualization

| **3D Airway Heatmap** | **Multi-Planar Localization** |
|:---:|:---:|
| ![Heatmap Demo](https://raw.githubusercontent.com/ZheChen1999/LeJEPA3D_CT/main/eval/heatmap_demo.gif) | ![Localization Demo](https://raw.githubusercontent.com/ZheChen1999/LeJEPA3D_CT/main/eval/localization_demo.gif) |

The AI-PACS platform renders real-time 3D voxel heatmaps from anomaly scores and automatically generates localization reports based on the standard bronchial nomenclature (S1–S10).

## 📊 Clinical Benchmarks

### 1. Human-AI Comparison: AI-PACS vs. Expert Radiologists
In a highly challenging validation set (n=35), AI-PACS significantly improved the detection rate of occult radiolucent objects.

| Metric | Manual Radiologist Review | **AI-PACS Platform** | Absolute Improvement |
| :--- | :--- | :--- | :--- |
| **Sensitivity** | 18.8% | **56.3%** | **+37.5% (P < 0.05)** |
| **Specificity** | 63.2% | **78.9%** | **+15.7%** |
| **Accuracy** | 42.9% | **68.6%** | **+25.7% (P < 0.05)** |

### 2. Comparison Across Learning Paradigms (Independent Cohort)
| Model | Accuracy | Sensitivity | Specificity | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Full AI-PACS (LeJEPA)** | **75.7%** | **64.3%** | **81.5%** | **51.4%** |
| 3D ResNet-18 (Supervised) | 69.1% | 57.3% | 74.2% | 44.4% |
| 3D DAE (Generative) | 67.8% | 61.4% | 72.1% | 43.1% |

## 🧠 Technical Overview

AI-PACS builds a "Healthy Airway Manifold" through self-supervised learning, enabling detection without the need for labeled foreign body datasets.

### Key Highlights:
- **SIGReg Regularization**: Uses variance and covariance constraints to collapse normal airway features into a standard isotropic Gaussian hypersphere $N(0, I)$. Foreign bodies, being unable to be contracted, manifest as statistical **outliers**.
- **Pathological Invariance**: Pre-trained on 804 unlabeled CT scans, allowing the model to automatically filter out structural noise from chronic diseases (e.g., inflammation, bronchiectasis), thereby reducing false positives.
- **Virtual Bronchoscopy Navigation**: Provides 3D path guidance from the trachea to the lesion, assisting surgeons in pre-operative digital rehearsals.

## 🧪 Ablation Study
We verified the robustness of the system by systematically removing core modules:
- **w/o Anatomical Mask**: Performance was hampered by background noise from lung parenchyma and vessels, dropping specificity to 79.2%.
- **w/o SIGReg Loss**: The lack of geometric manifold constraints resulted in blurred decision boundaries, causing the F1-Score to drop to 50.2%.

## 🚀 Quick Start

### Installation
```bash
git clone [https://github.com/ZheChen1999/LeJEPA3D_CT.git](https://github.com/ZheChen1999/LeJEPA3D_CT.git)
cd LeJEPA3D_CT
pip install -r requirements.txt
```

## Hyperparameters
**Optimizer:**
AdamW (Learning Rate: 1e-4)
Augmentation: 3D Random Crop & Gaussian BlurLoss 
Function: SIGReg + MSE
Hardware: NVIDIA RTX A5000 (Recommended VRAM ≥ 24GB)

**Inference Workflow**
Standardization: Resample NIfTI images to 1.0mm³ isotropic resolution.Airway 
Extraction: Invoke 3D U-Net to automatically extract the tracheobronchial tree mask.
Anomaly Scoring: Compute the $L_2$ norm score via the frozen LeJEPA encoder.
Localization: The system automatically completes S1-S10 regional registration and reporting.

## 📝 Citation
If this project is helpful to your research, please cite our paper:
Code snippet@article{Liu2025AIPACS,
  title={A PACS-Integrated Artificial Intelligence Platform for Visualizing Radiolucent Foreign Body Aspiration},
  author={Liu, Xiaofan and Chen, Zhe and Ni, Jixiang and Hu, Yi and Wang, Yihua and others},
  journal={npj Digital Medicine},
  volume={12},
  year={2025},
  publisher={Nature Publishing Group}
}
