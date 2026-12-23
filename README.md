<h1 align="center">Team Analytics Avengers</h1>

# Employee Attrition Prediction

Supervised binary classification pipeline to identify employees at risk of leaving an organization (`Attrition`: `Yes` / `No`), benchmarking **`GradientBoostingClassifier`** against **`RandomForestClassifier`**, **`AdaBoostClassifier`**, and **`XGBClassifier`**.

---

## Project Structure

| File | Description |
| :--- | :--- |
| [employee_attrition_prediction.ipynb](employee_attrition_prediction.ipynb) | End-to-end Jupyter Notebook covering EDA, preprocessing, model training, evaluation, and feature importance analysis |
| [employee_attrition.csv](employee_attrition.csv) | HR dataset (`1,470` employee records × `35` columns, `0` missing values, `0` duplicates) |

---

## Tech Stack

- **Language**: Python 3
- **Data & Analysis**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`GradientBoostingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `StandardScaler`, `train_test_split`), `xgboost` (`XGBClassifier`)

---

## Workflow Summary

1. **Exploratory Data Analysis (EDA)**
   - Checked class balance: `1,233` stayed (`83.88%`) vs. `237` left (`16.12%`).
   - Profiled demographic, workplace/tenure, satisfaction, and compensation distributions alongside numeric correlations.
   - Verified static/identifier columns (`EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`).
2. **Preprocessing & Feature Engineering**
   - Dropped zero-variance and identifier columns (`EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`).
   - Mapped target `Attrition` (`Yes` → `1`, `No` → `0`).
   - One-hot encoded (`drop_first=True`) categorical features (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`), expanding the feature space to `44` features.
   - Stratified `80/20` train-test split (`1,176` train / `294` test) with `StandardScaler` fit strictly on the training set.
3. **Model Benchmarking**
   - Trained `GradientBoostingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, and `XGBClassifier`.
   - Evaluated on unseen test data (`n = 294`) using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and confusion matrices.

---

## Benchmark Results (Test Set, n = 294)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.8299 | 0.3636 | 0.0851 | 0.1379 | **0.8084** |
| **XGBoost** | 0.8503 | **0.6154** | 0.1702 | 0.2667 | 0.8070 |
| **Gradient Boosting** | 0.8469 | 0.5714 | 0.1702 | 0.2623 | 0.7984 |
| **AdaBoost** | **0.8537** | 0.6111 | **0.2340** | **0.3385** | 0.7962 |

### Top Attrition Drivers (`GradientBoostingClassifier`)

1. `Age` (`0.1045`)
2. `MonthlyIncome` (`0.1024`)
3. `TotalWorkingYears` (`0.0995`)
4. `OverTime_Yes` (`0.0906`)
5. `StockOptionLevel` (`0.0487`)

---

## Quickstart

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook employee_attrition_prediction.ipynb
```
