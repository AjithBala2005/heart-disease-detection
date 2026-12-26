# Project Report: Heart Disease Prediction (KNN Classifier)

**Project:** Project 7 — Heart Disease Prediction  
**Primary Algorithm:** K-Nearest Neighbours (KNN) Classifier  
**Comparison Algorithms:** Logistic Regression, Decision Tree, Random Forest  
**Dataset Source:** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

---

## 1. Introduction

Cardiovascular diseases remain one of the leading causes of mortality worldwide. Early screening using routinely collected clinical attributes—such as age, blood pressure, cholesterol, electrocardiogram readings, and stress-test measurements—can help prioritize patients for further diagnostic evaluation.

This project implements a machine learning classification workflow using the **K-Nearest Neighbours (KNN)** algorithm as the primary model to predict heart disease presence, and compares it against three additional algorithms (**Logistic Regression**, **Decision Tree**, and **Random Forest**) in accordance with the project implementation guidelines.

> **Disclaimer:** This project is strictly for educational purposes and is not intended for clinical diagnosis or medical advice.

---

## 2. Problem Statement

Build a machine learning model to predict whether a person is likely to have heart disease (`target = 1`) or not (`target = 0`) based on medical attributes such as age, cholesterol, blood pressure, and maximum heart rate.

---

## 3. Dataset Description

The downloaded UCI archive (`heart+disease.zip`) contains processed files from four medical institutions:

| Cohort | Rows | Total Missing Values |
| :--- | :---: | :---: |
| **Cleveland (`processed.cleveland.data`)** | **303** | **6** |
| Hungarian (`processed.hungarian.data`) | 294 | 782 |
| Switzerland (`processed.switzerland.data`) | 123 | 273 |
| Long Beach VA (`processed.va.data`) | 200 | 698 |

We selected the **Cleveland Clinic Foundation** dataset because it is the standard ML benchmark referenced in `heart-disease.names` and has minimal missingness.

**Dataset Principal Investigators (Citation Request):**
- Robert Detrano, M.D., Ph.D. (Cleveland Clinic Foundation & V.A. Medical Center, Long Beach)
- Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest)
- William Steinbrunn, M.D. (University Hospital, Zurich)
- Matthias Pfisterer, M.D. (University Hospital, Basel)
- Donor: David W. Aha (July 1988)

**Features (13 predictors + 1 target):**

| Feature | Description |
| :--- | :--- |
| `age` | Age in years (29–77) |
| `sex` | Sex (`1` = Male, `0` = Female) |
| `cp` | Chest pain type (`1` = typical angina, `2` = atypical angina, `3` = non-anginal, `4` = asymptomatic) |
| `trestbps` | Resting blood pressure on admission (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (`1` = true, `0` = false) |
| `restecg` | Resting ECG results (`0` = normal, `1` = ST-T abnormality, `2` = LV hypertrophy) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (`1` = yes, `0` = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of peak exercise ST segment (`1` = upsloping, `2` = flat, `3` = downsloping) |
| `ca` | Number of major vessels (`0`–`3`) colored by fluoroscopy |
| `thal` | Thallium stress test result (`3` = normal, `6` = fixed defect, `7` = reversible defect) |
| `num` (Target) | Diagnosis (`0` = no disease, `1`–`4` = disease severity) |

**Binary Target Conversion:** `target = 0` (No Disease, `num == 0`: **164 patients, 54.1%**) vs `target = 1` (Heart Disease, `num > 0`: **139 patients, 45.9%**).

---

## 4. Data Preprocessing

1. **Missing Value Detection & Imputation:**  
   Only **6 missing values** exist in `processed.cleveland.data`: `ca` (4 missing) and `thal` (2 missing). To avoid data leakage, missing values were filled **after** splitting using statistics computed solely on the training set:
   - `ca` filled with training median = `0.0`
   - `thal` filled with training mode = `3.0`
2. **Duplicate Check:** **0 duplicate rows** were found.
3. **Range & Outlier Check:**  
   All attributes fall within valid documented codes and medically plausible ranges (zero occurs only in `oldpeak`, which is normal). One high cholesterol outlier (`chol = 564 mg/dl`) was retained because severe hypercholesterolemia is clinically possible.
4. **One-Hot Encoding:**  
   Nominal categorical columns (`cp`, `restecg`, `slope`, `thal`) were one-hot encoded using `pd.get_dummies(...)` so distance-based KNN does not treat arbitrary category labels (such as `3, 6, 7`) as numeric distances. This produced **22 features**.
5. **Train-Test Split:**  
   Stratified **80/20 split** (`random_state=42`): **242 training patients** and **61 test patients**, both preserving the **45.9%** disease rate.
6. **Feature Scaling:**  
   `StandardScaler` was **fit on the training set only** and applied to transform both training and test sets. This is essential for KNN because unscaled features like `chol` (range 126–564) otherwise dominate distance calculations.

---

## 5. Exploratory Data Analysis (EDA)

Key statistical findings across the 303 patients:

- **Strongest positive correlations with heart disease (`target`):**
  - `thal` (`+0.526`)
  - `ca` (`+0.460`)
  - `exang` (`+0.432`)
  - `oldpeak` (`+0.425`)
  - `cp` (`+0.414`)
  - `slope` (`+0.339`)
- **Strongest negative correlation:**
  - `thalach` (`-0.417`) — average max heart rate is **139.26 bpm** for disease patients vs **158.38 bpm** for healthy patients.
- **Disease rates by key categories:**
  - **Thallium test (`thal`):** Reversible defect (`7`) = **76.1%**, Fixed defect (`6`) = **66.7%**, Normal (`3`) = **22.3%**.
  - **Major vessels (`ca`):** `0` vessels = **26.1%**, `1` = **67.7%**, `2` = **81.6%**, `3` = **85.0%**.
  - **Exercise angina (`exang`):** Yes (`1`) = **76.8%** vs No (`0`) = **30.9%**.
  - **Chest pain (`cp`):** Asymptomatic (`4`) = **72.9%** vs Atypical angina (`2`) = **18.0%**.
  - **ST Slope (`slope`):** Flat (`2`) = **65.0%**, Downsloping (`3`) = **57.1%**, Upsloping (`1`) = **25.4%**.
  - **Sex (`sex`):** Male (`1`) = **55.3%** vs Female (`0`) = **25.8%**.
- **Weakest linear signals:** `fbs` (`+0.025`) and `chol` (`+0.085`).

---

## 6. Data Visualisation

All charts were created using **Matplotlib** and **Seaborn** and saved in `figures/`:

1. **Target Distribution:** [`figures/01_target_distribution.png`](figures/01_target_distribution.png) — Original `0–4` severity counts and balanced binary target (`164` No Disease vs `139` Disease).
2. **Numeric Feature Distributions:** [`figures/02_numeric_distributions.png`](figures/02_numeric_distributions.png) — Histograms and KDE curves for `age`, `trestbps`, `chol`, `thalach`, and `oldpeak`.
3. **Categorical Counts vs Target:** [`figures/03_categorical_counts.png`](figures/03_categorical_counts.png) — Heart disease counts across `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, and `thal`.
4. **Boxplots (Outlier Check):** [`figures/04_boxplots_outliers.png`](figures/04_boxplots_outliers.png) — Spread and outliers for numeric features grouped by target.
5. **Correlation Heatmap:** [`figures/05_correlation_heatmap.png`](figures/05_correlation_heatmap.png) — Pairwise correlations across all features and `target`.
6. **KNN `k` Selection Curve:** [`figures/06_knn_k_selection.png`](figures/06_knn_k_selection.png) — 5-fold cross-validation accuracy across `k = 1..25`.
7. **Confusion Matrices:** [`figures/07_confusion_matrices.png`](figures/07_confusion_matrices.png) — 2×2 grid comparing true/false predictions across all 4 models.
8. **ROC Curves:** [`figures/08_roc_curves.png`](figures/08_roc_curves.png) — ROC-AUC comparison across all 4 models.
9. **Model Performance Comparison:** [`figures/09_model_comparison.png`](figures/09_model_comparison.png) — Grouped bar chart of test metrics.

---

## 7. Model Implementation

Four classification algorithms were trained on the exact same stratified 80/20 split:

1. **K-Nearest Neighbours (KNN) — Primary Model**
   - First tested **unscaled vs scaled** (`k=5`), proving feature scaling improves test accuracy from **72.1%** to **85.2%** (+13.1 percentage points).
   - Tuned `k` from `1` to `25` using **5-fold cross-validation** on the scaled training set, selecting **`k = 24`** (best mean CV accuracy = **84.7%**).
2. **Logistic Regression:** `LogisticRegression(max_iter=1000, random_state=42)` on scaled features.
3. **Decision Tree:** `DecisionTreeClassifier(max_depth=4, random_state=42)` on unscaled encoded features.
4. **Random Forest:** `RandomForestClassifier(n_estimators=100, random_state=42)` on unscaled encoded features.

The trained KNN bundle (model, scaler, column list, and imputation values) is saved to `models/knn_heart_disease.joblib` for reuse.

---

## 8. Results

### Model Performance Comparison (Held-Out Test Set, `n = 61`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN (`k=24`)** | **0.9016** | **0.8929** | **0.8929** | **0.8929** | **0.9502** | **0.8469** |
| Random Forest | 0.8689 | 0.8333 | 0.8929 | 0.8621 | 0.9291 | 0.7974 |
| Logistic Regression | 0.8361 | 0.8000 | 0.8571 | 0.8276 | 0.9394 | 0.8262 |
| Decision Tree | 0.7869 | 0.7419 | 0.8214 | 0.7797 | 0.8642 | 0.7477 |

### Detailed Classification Report — KNN (`k=24`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| No Disease (`0`) | 0.91 | 0.91 | 0.91 | 33 |
| Disease (`1`) | 0.89 | 0.89 | 0.89 | 28 |
| **Accuracy** | | | **0.90** | **61** |

- **Confusion Matrix (KNN, `k=24`):** TN = 30, FP = 3, FN = 3, TP = 25 (only **6 misclassifications out of 61 test patients**).
- **Sample Patient Predictions (via saved KNN bundle):**
  - Low-risk profile → **Unlikely Heart Disease (4.2% probability)**
  - High-risk profile → **Likely Heart Disease (95.8% probability)**

---

## 9. Conclusion

- The **tuned KNN Classifier (`k=24`)** achieved the strongest overall performance on both the held-out test set (**90.16% Accuracy, 89.29% Recall, 89.29% F1-Score, 0.9502 ROC-AUC**) and 5-fold cross-validation (**84.69% CV Accuracy**), outperforming Random Forest, Logistic Regression, and Decision Tree.
- **Feature scaling** was decisive for KNN performance, raising accuracy at `k=5` from **72.1%** to **85.2%**.
- **Random Forest** and **Logistic Regression** also delivered solid predictive power (ROC-AUC 0.929 and 0.939 respectively), confirming the robustness of the clinical predictors (`thal`, `ca`, `exang`, `oldpeak`, `cp`, `thalach`).
- **Limitations & Future Work:** The Cleveland cohort is small (`n = 303`, collected in 1988), so results can vary across splits. Future improvements could combine harmonized records from the other three UCI cohorts, tune probability thresholds to maximize screening Recall, and evaluate larger modern clinical datasets.
