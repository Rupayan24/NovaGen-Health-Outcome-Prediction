# NovaGen Research Labs — Health Outcome Prediction

A binary classification machine learning project predicting health outcomes from a 22-feature tabular dataset (~9,500 records) for **NovaGen Research Labs**. Eight model configurations spanning linear, kernel, bagging, and boosting families were systematically evaluated and cross-validated to identify the most accurate and reliable model.

---

## Project Highlights
- **Best Model:** `XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1)`
- **Test Accuracy:** **95.67%** (up **+14.38%** from the Logistic Regression baseline)
- **Mean 5-Fold CV F1-Score:** **0.9474** (range: `0.9386` – `0.9570`)
- **Test Recall (Class 1):** **0.97** (only **50** False Negatives out of 1,494 positive cases)
- **Test F1-Score (Class 1):** **0.96**

---

## Model Comparison

| Model | Scaling | Train Accuracy | Test Accuracy | Recall (Class 1) | F1-Score (Class 1) | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (`lr=0.1`, `depth=8`, `n=200`)** | No | 99.99% | **95.67%** | **0.97** | **0.96** | 50 |
| **Gradient Boosting (`lr=0.1`, `depth=8`, `n=100`)** | No | 100.00% | 95.60% | **0.97** | **0.96** | **48** |
| **Random Forest (`max_depth=None`, `n=200`)** | No | 100.00% | 94.38% | 0.96 | 0.95 | 57 |
| **SVC (RBF Kernel)** | Yes | 94.87% | 93.02% | 0.95 | 0.93 | 80 |
| **AdaBoost (`depth=3`, `lr=0.1`, `n=100`)** | No | 88.26% | 88.69% | 0.92 | 0.89 | 124 |
| **Gradient Boosting (`lr=1.0`, `depth=1`)** | No | 85.74% | 85.79% | 0.87 | 0.86 | 193 |
| **Random Forest (`max_depth=3`, `n=200`)** | No | 82.85% | 82.86% | 0.90 | 0.85 | 146 |
| **Logistic Regression** | Yes | — | 81.29% | 0.82 | 0.82 | 262 |

### 5-Fold Cross-Validation (Top 2 Models)
| Model | Fold F1 Scores | Mean CV F1 |
| :--- | :--- | :---: |
| **XGBoost** | `[0.9516, 0.9423, 0.9570, 0.9474, 0.9386]` | **0.9474** |
| **Gradient Boosting** | `[0.9510, 0.9423, 0.9486, 0.9454, 0.9361]` | 0.9447 |

---

## Key Takeaways
1. **Non-linear signal:** Jumping from **81.29%** (Logistic Regression) to **93.02%** (SVC with RBF kernel) confirmed strong non-linear relationships across the 22 health indicators.
2. **Shallow trees underfit:** Restricting depth (`max_depth=1` in Gradient Boosting or `max_depth=3` in Random Forest) capped accuracy at ~83–86%. Allowing deeper splits (`max_depth=8` or unpruned forests) lifted accuracy past 94–95%.
3. **Scaling strategy matters:** Feature scaling was critical for Logistic Regression and SVC, while tree-based ensembles performed strongly on unscaled inputs.
4. **XGBoost wins on generalization:** Although Gradient Boosting had 2 fewer False Negatives on this split (48 vs. 50), XGBoost delivered higher test accuracy (**95.67%**), fewer False Positives (**74** vs. **78**), and a stronger 5-fold CV F1 (**0.9474** vs. **0.9447**).

---

## Tech Stack
- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`
- **Environment:** JupyterLab

---

## How to Run
```bash
git clone [https://github.com/Rupayan24/NovaGen-Health-Outcome-Prediction.git](https://github.com/Rupayan24/NovaGen-Health-Outcome-Prediction.git)
cd NovaGen-Health-Outcome-Prediction
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib jupyterlab
jupyter lab
