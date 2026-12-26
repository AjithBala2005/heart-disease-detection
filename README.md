# Heart Disease Prediction (KNN Classifier)

Project 7 implementation predicting whether a patient is likely to have heart disease using the **UCI Heart Disease (Cleveland)** dataset, with **K-Nearest Neighbours (KNN)** as the primary classifier and comparisons against **Logistic Regression**, **Decision Tree**, and **Random Forest**.

**Dataset Source:** https://archive.ics.uci.edu/dataset/45/heart+disease

---

## Results Summary (Test Set, `n = 61`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN (`k=24`)** | **0.9016** | **0.8929** | **0.8929** | **0.8929** | **0.9502** | **0.8469** |
| Random Forest | 0.8689 | 0.8333 | 0.8929 | 0.8621 | 0.9291 | 0.7974 |
| Logistic Regression | 0.8361 | 0.8000 | 0.8571 | 0.8276 | 0.9394 | 0.8262 |
| Decision Tree | 0.7869 | 0.7419 | 0.8214 | 0.7797 | 0.8642 | 0.7477 |

*Feature scaling raised KNN (`k=5`) test accuracy from **72.1%** (unscaled) to **85.2%** (scaled), and tuning `k` via 5-fold CV selected **`k = 24`**.*

---

## Project Structure

```text
.
├── heart_disease_prediction.ipynb   # Complete step-by-step Jupyter Notebook (Steps 1–8)
├── PROJECT_REPORT.md                # Structured project report
├── README.md                        # Repository overview
├── requirements.txt                 # Python dependencies
├── heart+disease.zip                # Original UCI dataset archive
├── data/                            # Extracted dataset files (processed.cleveland.data, etc.)
├── figures/                         # Saved Matplotlib & Seaborn visualizations
├── models/
│   └── knn_heart_disease.joblib     # Saved KNN model bundle (model, scaler, columns)
└── results/
    └── model_comparison.csv         # Exported evaluation metrics table
```

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `heart_disease_prediction.ipynb` in Jupyter Notebook or VS Code.

---

## Dataset Citation

As requested by the dataset authors in `data/heart-disease.names`:
- **Cleveland Clinic Foundation & V.A. Medical Center, Long Beach:** Robert Detrano, M.D., Ph.D.
- **Hungarian Institute of Cardiology, Budapest:** Andras Janosi, M.D.
- **University Hospital, Zurich, Switzerland:** William Steinbrunn, M.D.
- **University Hospital, Basel, Switzerland:** Matthias Pfisterer, M.D.
- **Donor:** David W. Aha (July 1988)

> **Disclaimer:** Educational project only — not a medical diagnostic tool.
