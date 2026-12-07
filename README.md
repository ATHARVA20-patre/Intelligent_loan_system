# 🏦 Intelligent Loan Approval System

A supervised machine learning project that predicts whether a loan application will be **approved or rejected** based on the applicant's financial and personal profile. The project covers the full ML workflow: data cleaning, exploratory analysis, encoding, feature engineering, and comparison of multiple classification models.

---

## 📌 Problem Statement

Banks receive thousands of loan applications, and manual screening is slow and inconsistent. This project builds a binary classifier that supports faster, data-driven decisions:

- **Target variable:** `Loan_Approved` (Yes / No)
- **Task:** Binary classification

---

## 📊 Dataset

- **File:** `loan_approval_data.csv`
- **Size:** 1,000 applicants × 20 columns
- **Class distribution:** imbalanced, with roughly 30% approved applications (based on the test split: 61 approved vs 139 rejected)

| Type | Features |
|------|----------|
| **Numerical** | Applicant_Income, Coapplicant_Income, Age, Dependents, Credit_Score, Existing_Loans, DTI_Ratio, Savings, Collateral_Value, Loan_Amount, Loan_Term |
| **Categorical** | Employment_Status, Marital_Status, Loan_Purpose, Property_Area, Education_Level, Gender, Employer_Category |
| **Target** | Loan_Approved |

> The raw data contained **missing values (~5% per column)**, which were handled during preprocessing.

---

## 🔄 Project Workflow

### 1. Data Cleaning
- Inspected data with `info()`, `describe()`, and `isnull()`
- Imputed missing **numerical** values with the **mean**
- Imputed missing **categorical** values with the **most frequent** value
- Dropped `Applicant_ID` (a non-informative identifier)

### 2. Exploratory Data Analysis (EDA)
- Class balance (pie chart) of approved vs rejected loans
- Distribution plots for income, co-applicant income, and credit score
- Box plots of Income, Credit Score, DTI Ratio, and Savings against loan status to spot outliers and patterns
- Correlation heatmap to check feature relationships and multicollinearity

**Key insight:** `Credit_Score` has by far the strongest correlation with approval (~0.45), followed by `Applicant_Income` (~0.12).

### 3. Feature Encoding
- **Label Encoding** for `Education_Level` and the target variable
- **One-Hot Encoding** (`drop="first"`) for nominal categorical features

### 4. Train-Test Split & Scaling
- 80/20 split (`random_state=42`)
- `StandardScaler` fit on the training data only, then applied to the test data

### 5. Feature Engineering
- Added polynomial features: `DTI_Ratio²` and `Credit_Score²`
- Replaced the original `DTI_Ratio` and `Credit_Score` with the squared versions to capture non-linear effects
- Experimented with a log transform of `Applicant_Income` to reduce skew

### 6. Model Training & Evaluation
Three supervised models were trained and compared using Accuracy, Precision, Recall, F1-score, and the Confusion Matrix:

- Logistic Regression
- Gaussian Naive Bayes
- K-Nearest Neighbors (k = 3)

---

## 📈 Results

### Before feature engineering

| Model | Accuracy | Precision | Recall | F1 |
|-------|:--------:|:---------:|:------:|:--:|
| Logistic Regression | 0.865 | 0.783 | 0.770 | 0.777 |
| Naive Bayes | 0.865 | 0.804 | 0.738 | 0.769 |
| KNN (k=3) | 0.745 | 0.609 | 0.459 | 0.523 |

### After feature engineering

| Model | Accuracy | Precision | Recall | F1 |
|-------|:--------:|:---------:|:------:|:--:|
| **Logistic Regression** | **0.880** | 0.785 | **0.836** | **0.810** |
| Naive Bayes | 0.860 | **0.811** | 0.705 | 0.754 |
| KNN (k=3) | 0.750 | 0.590 | 0.590 | 0.590 |

**Confusion matrix (Logistic Regression, final):**

|  | Predicted Rejected | Predicted Approved |
|--|:--:|:--:|
| **Actual Rejected** | 125 | 14 |
| **Actual Approved** | 10 | 51 |

### Takeaways
- **Logistic Regression** is the best overall model after feature engineering, with the highest accuracy (88%), recall, and F1-score.
- **Naive Bayes** achieves the highest precision (~81%), making it the most "cautious" model, which is useful if wrongly approving a bad loan is the costliest mistake.
- **KNN** performed worst, likely because the feature space is high-dimensional after one-hot encoding.
- Feature engineering improved Logistic Regression's recall from **77% → 84%** and F1 from **0.78 → 0.81**.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- **Environment:** Jupyter Notebook

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Launch the notebook
jupyter notebook intelligent_loan_sys.ipynb
```

> Make sure `loan_approval_data.csv` is in the same folder as the notebook.

---

## 📁 Repository Structure

```
├── intelligent_loan_sys.ipynb   # Complete project notebook
├── loan_approval_data.csv       # Dataset
└── README.md
```

---

## 🔮 Future Improvements

- Handle class imbalance with SMOTE or class weights
- Try tree-based models (Random Forest, XGBoost) and SVM
- Hyperparameter tuning with GridSearchCV and cross-validation
- Fit the imputer and scalers inside a `Pipeline` to avoid data leakage
- Add a ROC-AUC curve and feature-importance analysis
- Check the model for bias across sensitive attributes such as `Gender`
- Deploy as a web app using Streamlit or Flask

---

## 👤 Author

**Atharva Patre**
[GitHub](https://github.com/ATHARVA20-patre) · [LinkedIn](https://linkedin.com/in/<your-profile>)

⭐ If you found this project useful, consider giving it a star!
