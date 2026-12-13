# 👥 Employee Attrition Prediction using Artificial Neural Network (ANN)

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

A deep learning project that predicts whether an employee is likely to leave a company, using the **IBM HR Analytics Employee Attrition** dataset. 🧠📊

---

## 📑 Table of Contents
- [🎯 Objective](#-objective)
- [📂 Dataset](#-dataset)
- [🛠️ Tech Stack](#️-tech-stack)
- [🔄 Project Workflow](#-project-workflow)
- [🧬 Model Architecture](#-model-architecture)
- [📈 Results](#-results)
- [🔍 Key Insights](#-key-insights)
- [⚠️ Limitations](#️-limitations)
- [🚀 Future Improvements](#-future-improvements)
- [▶️ How to Run](#️-how-to-run)
- [📁 Repository Structure](#-repository-structure)

---

## 🎯 Objective
Identify employees at risk of leaving so HR teams can understand attrition patterns and design data-driven **retention strategies**. 💼🤝

## 📂 Dataset
- **Source:** IBM HR Analytics Employee Attrition & Performance (`WA_Fn-UseC_-HR-Employee-Attrition.csv`), available on Kaggle.
- **Size:** 1,470 employees × 35 columns, no missing values, no duplicates ✅
- **Target:** `Attrition` (Yes / No)
- **Class balance:** 83.9% stayed 🟢 vs 16.1% left 🔴 (about 5.2 : 1, imbalanced)
- **Dropped columns:** `EmployeeCount`, `Over18`, `StandardHours` (constant) and `EmployeeNumber` (ID) 🗑️

## 🛠️ Tech Stack
| Purpose | Tools |
|---|---|
| Language | 🐍 Python |
| Data handling | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn 📊 |
| Preprocessing and metrics | scikit-learn |
| Deep learning | TensorFlow / Keras 🧠 |
| Model saving | joblib |

## 🔄 Project Workflow
1. 🧹 **Data cleaning**: null and duplicate checks, removal of constant and ID columns
2. 🔎 **EDA**: attrition by gender, department and job satisfaction; age, income and tenure distributions; correlation heatmap
3. 🔤 **Encoding**: `LabelEncoder` for the target, one-hot encoding (`drop_first=True`) for 7 categorical columns → 44 features
4. ✂️ **Train/test split**: 80/20, stratified, `random_state=42` (1,176 / 294 rows)
5. 🌲 **Feature selection**: Random Forest importance on the **training set only** → top 15 features (no data leakage)
6. ⚖️ **Scaling**: `StandardScaler` fitted on train, applied to test
7. 🧠 **Modelling**: ANN trained for 50 epochs, batch size 32, 20% validation split
8. 📏 **Evaluation**: accuracy, precision, recall, F1, confusion matrix, ROC-AUC
9. 💾 **Saving**: model (`.keras`) and scaler (`.pkl`) exported for reuse

## 🧬 Model Architecture
```
Input (15 features)
   │
Dense(64, ReLU) ──► Dropout(0.2)
   │
Dense(32, ReLU) ──► Dropout(0.2)
   │
Dense(1, Sigmoid)  ──► probability of attrition
```
- **Parameters:** 3,137 trainable
- **Optimizer:** Adam | **Loss:** Binary cross-entropy

## 📈 Results
Evaluated on 294 unseen test employees (247 stayed, 47 left), threshold = 0.5:

| Metric | Score |
|---|---|
| ✅ Accuracy | **85.71%** |
| 🎯 Precision (Attrition) | 0.647 |
| 🔔 Recall (Attrition) | 0.234 |
| ⚖️ F1-score (Attrition) | 0.344 |
| 📉 ROC-AUC | **0.739** |
| 🔻 Test loss | 0.392 |

**Confusion matrix** (reconstructed from the reported precision, recall and support):

| | Predicted: Stay | Predicted: Leave |
|---|---|---|
| **Actual: Stay** | 241 | 6 |
| **Actual: Leave** | 36 | 11 |

### 🌟 Top features (Random Forest importance)
`MonthlyIncome` · `Age` · `TotalWorkingYears` · `DailyRate` · `HourlyRate` · `DistanceFromHome` · `MonthlyRate` · `YearsAtCompany` · `OverTime_Yes` · `YearsWithCurrManager` · `NumCompaniesWorked` · `PercentSalaryHike` · `EnvironmentSatisfaction` · `TrainingTimesLastYear` · `YearsInCurrentRole`

## 🔍 Key Insights
- 🏢 Attrition is highest in **Sales (20.6%)** and **Human Resources (19.0%)**, lower in **R&D (13.8%)**.
- 💰 Compensation, age, experience and tenure are the strongest predictors; overtime is the only one-hot feature in the top 15.
- 🔗 Pay, job level and total experience are highly correlated (JobLevel–MonthlyIncome r = 0.95).
- 🧐 The model is very good at spotting who will **stay** (recall 0.98) but catches only **23%** of those who will **leave**.
- ⚠️ A model that always predicts "stay" would already score 84.0% accuracy, so accuracy alone overstates performance.

## ⚠️ Limitations
- Class imbalance was not corrected (no class weights or resampling).
- Single train/test split, no cross-validation, no tuned threshold.
- Mild overfitting after about epoch 19 (no early stopping).
- No comparison with simpler models (logistic regression, Random Forest, XGBoost).
- The dataset is fictional, so results may not transfer to a real company.

## 🚀 Future Improvements
- ⚖️ Use `class_weight`, SMOTE or oversampling to boost recall
- 🎚️ Tune the decision threshold with the precision-recall curve
- 🔁 Add stratified k-fold cross-validation
- ⏹️ Add `EarlyStopping` and `ModelCheckpoint`
- 🏁 Benchmark against tree-based models
- 🔬 Add SHAP explanations for individual predictions
- 🌐 Deploy as a Streamlit or Flask app for HR teams

## ▶️ How to Run
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow joblib

# 3. Download the dataset from Kaggle and place it next to the notebook
#    (update the read_csv path in the notebook, which currently points to /content/ for Google Colab)

# 4. Launch the notebook
jupyter notebook HR_Employee_Attrition_Prediction_DL_Project.ipynb
```

### 🔮 Predict with the saved model
```python
import joblib, pandas as pd
from tensorflow.keras.models import load_model

model  = load_model("employee_attrition_ann.keras")
scaler = joblib.load("employee_attrition_scaler.pkl")

# one row with the 15 selected features, in this exact order
features = ['MonthlyIncome', 'Age', 'TotalWorkingYears', 'DailyRate', 'HourlyRate',
            'DistanceFromHome', 'MonthlyRate', 'YearsAtCompany', 'OverTime_Yes',
            'YearsWithCurrManager', 'NumCompaniesWorked', 'PercentSalaryHike',
            'EnvironmentSatisfaction', 'TrainingTimesLastYear', 'YearsInCurrentRole']

employee = pd.DataFrame([[...]], columns=features)   # fill in the values
prob = model.predict(scaler.transform(employee))[0][0]
print("May leave 🚪" if prob >= 0.5 else "May stay 🏠", f"(probability = {prob:.2f})")
```

## 📁 Repository Structure
```
├── HR_Employee_Attrition_Prediction_DL_Project.ipynb   # full analysis and model
├── employee_attrition_ann.keras                        # trained ANN (generated by the notebook)
├── employee_attrition_scaler.pkl                       # fitted StandardScaler (generated)
├── WA_Fn-UseC_-HR-Employee-Attrition.csv               # dataset (download from Kaggle)
└── README.md
```

## 🙌 Acknowledgements
Dataset created by IBM data scientists and shared on Kaggle. 📚

⭐ If you found this project useful, consider giving the repo a star!
