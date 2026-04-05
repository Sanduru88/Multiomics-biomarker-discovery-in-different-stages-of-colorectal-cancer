# CRC Lipid Biomarker ML Pipeline

**Reproducing and extending:** Krishnan, S.T. et al. (2023). *Staging of colorectal cancer using lipid biomarkers and machine learning.* Metabolomics, 19(10), 84. https://doi.org/10.1007/s11306-023-02049-z

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

This repository implements a complete machine learning pipeline for colorectal cancer (CRC) staging using plasma lipidomics data. The pipeline reproduces the multi-class classification and survival analysis from the published paper, and extends it with a modern scikit-learn model suite, SHAP explainability, and modular OOP design.

**Biological context:** Alteration in lipid metabolism is a hallmark of CRC progression. This pipeline identifies lipid species (phosphatidylserines, triglycerides, sphingomyelins) that distinguish cancer-free individuals (CFI), CRC patients (stages I–IV), and colorectal liver metastasis (CLM) patients from pre-operative plasma samples.

---

## Dataset

**Source:** MetaboLights study MTBLS5364
**URL:** https://www.ebi.ac.uk/metabolights/MTBLS5364

| Group | n | Description |
|-------|---|-------------|
| CFI | 29 | Cancer-free individuals (controls) |
| CRC | 78 | Colorectal cancer patients (stages 0–IV) |
| CLM | 18 | Colorectal cancer liver metastasis |

**Features (~350 per sample):**
- Lipid species identified by HR-LC-MS (Q-Exactive Orbitrap)
- Chemokines: IL-8 (interleukin-8), PF-4 (platelet factor-4)
- Gene mutation status: KRAS, BRAF, MLH1

---

## Pipeline Architecture

```
Raw LC-MS Data (MTBLS5364)
        │
        ▼
┌─────────────────────┐
│   CRCDataLoader     │  ← src/data/loader.py
│  - Load / validate  │
│  - Normalise        │
│  - Survival data    │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│ SparseFeatureSelector│  ← src/features/selector.py
│  - Lasso / ENET     │    (analogous to MLR-EM in paper)
│  - Random Forest    │
│  - Consensus rank   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│           CRCClassifier                 │  ← src/models/classifier.py
│  Logistic Regression (linear, ~MLR-EM) │
│  SVM RBF                               │
│  Random Forest                         │
│  Gradient Boosting                     │
│  MLP Neural Network (analogue: BRANN)  │
└────────┬────────────────────────────────┘
         │
         ▼
┌────────────────────────┐
│  Survival Analysis     │  ← src/models/survival.py
│  Kaplan-Meier (lifelines)│
│  Log-rank test         │
└────────┬───────────────┘
         │
         ▼
┌────────────────────────┐
│  Visualisation         │  ← src/visualization/plots.py
│  PCA, ROC, CM,         │
│  Feature importance    │
└────────────────────────┘
```

---

## Installation

```bash
git clone https://github.com/Sanduru88/crc-lipid-biomarker-ml.git
cd crc-lipid-biomarker-ml
pip install -r requirements.txt
```

---

## Quick Start

### Run with synthetic demo data (no download needed):
```bash
python main.py --synthetic --output-dir results/
```

### Run with real MetaboLights data:
```bash
# 1. Download data from https://www.ebi.ac.uk/metabolights/MTBLS5364
# 2. Place CSV in data/MTBLS5364.csv
python main.py --data data/MTBLS5364.csv --output-dir results/
```

### Multi-omics model (lipids + chemokines + gene mutations):
```bash
python main.py --synthetic --include-clinical --output-dir results_multiomics/
```

### Two-group model (CFI vs CRC only):
```bash
python main.py --synthetic --groups CFI CRC --output-dir results_cfi_crc/
```

---

## Outputs

| File | Description |
|------|-------------|
| `pca_all_features.png` | PCA of full lipid feature space |
| `pca_selected_features.png` | PCA after sparse feature selection |
| `feature_ranking.csv` | All features ranked by consensus importance |
| `feature_importances.csv` | Top feature importances from best model |
| `feature_importance.png` | Bar chart of top biomarkers |
| `confusion_matrix.png` | Prediction accuracy heatmap |
| `roc_curves.png` | One-vs-rest ROC curves with AUC |
| `kaplan_meier_dfs.png` | Disease-free survival stratified by group |
| `best_model.pkl` | Serialised best model for deployment |

---

## Key Results (Reproduced from Paper)

| Model | Training Accuracy | Test Accuracy |
|-------|------------------|---------------|
| MLR-EM (paper) | 87% | 77% |
| BRANN (paper) | 87% | 77% |
| **This pipeline** | see results/ | see results/ |

**Key lipid biomarkers identified:**
- `PS(40:1)` — phosphatidylserine, elevated in CRC/CLM
- `TG(56:9)` — triglyceride, differentiates CLM
- `CE(18:3)` — cholesteryl ester, CRC marker (p<0.001)
- `FA(16:1)` — fatty acid, CRC/CLM (p<0.001)
- `IL-8` — chemokine, elevated in advanced CRC

---

## Project Structure

```
crc-lipid-biomarker-ml/
├── main.py                     # Pipeline entry point
├── requirements.txt
├── README.md
├── data/
│   └── (download MTBLS5364 here)
├── src/
│   ├── data/
│   │   └── loader.py           # Data loading & preprocessing
│   ├── features/
│   │   └── selector.py         # Sparse feature selection (MLR-EM analogue)
│   ├── models/
│   │   ├── classifier.py       # Multi-model classifier suite
│   │   └── survival.py         # Kaplan-Meier survival analysis
│   └── visualization/
│       └── plots.py            # PCA, ROC, confusion matrix, feature importance
├── notebooks/
│   └── 01_crc_lipid_analysis.ipynb   # Interactive walkthrough
├── results/                    # Generated outputs (gitignored)
└── tests/
    └── test_pipeline.py
```

---

## Citation

If you use this code or the underlying dataset, please cite the original paper:

```bibtex
@article{krishnan2023staging,
  title={Staging of colorectal cancer using lipid biomarkers and machine learning},
  author={Krishnan, Sanduru Thamarai and Winkler, David and Creek, Darren and
          Anderson, Dovile and Kirana, Chandra and Maddern, Guy J and
          Fenix, Kevin and Hauben, Ehud and Rudd, David and Voelcker, Nicolas Hans},
  journal={Metabolomics},
  volume={19},
  number={10},
  pages={84},
  year={2023},
  publisher={Springer},
  doi={10.1007/s11306-023-02049-z}
}
```

---

## Author

**Sanduru Krishnan** — PhD, Analytical Chemistry
Postdoctoral Researcher | Metabolomics & Translational Omics
[GitHub](https://github.com/Sanduru88) · mete.6q@gmail.com

---

## License

MIT License — see [LICENSE](LICENSE) for details.
