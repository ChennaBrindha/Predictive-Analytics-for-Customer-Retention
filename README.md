# 📉 Predictive Analytics for Customer Retention
![Uploading image.png…]()


![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red?logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-ff4b4b?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> Predicting telecom customer churn using EDA, feature engineering, and machine learning
> with **Random Forest**, **XGBoost**, and **Logistic Regression**.

🔗 **GitHub**: [ChennaBrindha/Predictive-Analytics-for-Customer-Retention](https://github.com/ChennaBrindha/Predictive-Analytics-for-Customer-Retention)  
📄 **Reference**: [Nature Scientific Reports 2024 — CCP-Net Hybrid Neural Network for Churn Prediction](https://www.nature.com/articles/s41598-024-79603-9)

---

## 📌 Problem Statement

Customer churn is one of the biggest challenges in the telecom industry. Acquiring a new customer costs **5–7× more** than retaining an existing one. This project builds an end-to-end machine learning pipeline that:

- Identifies **which customers are likely to churn**
- Uncovers **why** they are at risk through feature importance and EDA
- Recommends **targeted retention actions** based on model insights

---

## 📊 Dataset

| Property | Details |
|---|---|
| Source | [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Rows | 7,043 customers |
| Original Features | 20 columns |
| After Engineering | 30+ features |
| Target | `Churn` — Yes (1) / No (0) |
| Churn Rate | 26.5% — class imbalanced |

---

## 🗂️ Project Structure

```
Predictive-Analytics-for-Customer-Retention/
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← Raw Kaggle dataset
│
├── preprocessing.py                        ← Data cleaning & encoding
├── eda.py                                  ← Exploratory data analysis
├── feature_engineering.py                  ← Feature creation & selection
├── model.py                                ← Model training & comparison
│
├── telco_churn_cleaned.csv                 ← Output of preprocessing.py
├── telco_churn_features.csv                ← Output of feature_engineering.py
│
├── eda_overview.png                        ← Churn distributions & scatter
├── eda_boxplots.png                        ← Boxplots by churn status
├── eda_churn_by_features.png               ← Churn rate by key features
├── eda_correlation_heatmap.png             ← Feature correlation matrix
├── fe_new_features.png                     ← Engineered feature distributions
├── model_comparison.png                    ← Metrics + ROC + Confusion matrices
├── model_feature_importance.png            ← RF & XGBoost feature importance
├── model_lr_coefficients.png               ← Logistic Regression coefficients
│
├── requirements.txt                        ← Python dependencies
└── README.md                               ← This file
```

---

## 🔍 EDA Highlights

| | |
|---|---|
| ![EDA Overview](eda_overview.png) | ![Churn by Features](eda_churn_by_features.png) |
| ![Correlation Heatmap](eda_correlation_heatmap.png) | ![Boxplots](eda_boxplots.png) |

**Key findings from EDA:**

| Finding | Insight |
|---|---|
| **Contract type** | Month-to-month customers churn at **43%** vs 13% for annual plans — 3× higher |
| **Tenure** | **62%** of all churn events occur within the first 12 months |
| **Monthly charges** | Customers paying **>$70/month** are significantly more at risk |
| **Internet service** | Fiber optic customers churn at **42%** vs 19% for DSL |
| **Tech Support** | Customers without tech support add-ons churn significantly more |
| **Senior Citizens** | Senior customers churn at a higher rate than non-seniors |

---

## ⚙️ Feature Engineering

New features created in `feature_engineering.py` to capture business logic:

| Feature | Formula | Business Meaning |
|---|---|---|
| `ChargePerMonth` | `TotalCharges / tenure` | Average spend per month |
| `NumServices` | Count of active services | More services = more stickiness |
| `HasStreaming` | `StreamingTV OR StreamingMovies` | Engagement with entertainment |
| `HasSecurity` | `OnlineSecurity OR DeviceProtection` | Engagement with protection services |
| `HighValue` | `MonthlyCharges > 70` | High-revenue customer flag |
| `TenureBucket` | Binned tenure groups | Early / mid / long-term customer |

These engineered features ranked **in the top 10** of both Random Forest and XGBoost feature importances.

![Feature Engineering](fe_new_features.png)

---

## 🤖 Model Results

Three models trained on `telco_churn_features.csv` with **class imbalance handled** via
`class_weight='balanced'` (LR & RF) and `scale_pos_weight` (XGBoost).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.783 | 0.581 | 0.655 | 0.616 | 0.835 |
| Random Forest | 0.763 | 0.542 | 0.695 | 0.609 | 0.831 |
| **XGBoost** ✅ | **0.775** | **0.566** | **0.650** | **0.605** | **0.830** |

![Model Comparison](model_comparison.png)

**Why ROC-AUC over Accuracy?**
A model predicting "no churn" for every customer gets **73.5% accuracy** but catches
**zero** churners. ROC-AUC measures true discrimination regardless of class imbalance.

**Why Recall matters most?**
Missing a churner (False Negative) costs more than a false alarm (False Positive).
A missed churner = lost revenue. A false alarm = a slightly unnecessary retention offer.

---

## 🏆 Feature Importance

![Feature Importance](model_feature_importance.png)
![LR Coefficients](model_lr_coefficients.png)

Top drivers of churn across all models:

1. **Contract type** — Month-to-month is the strongest churn signal
2. **Tenure** — New customers are the highest risk group
3. **MonthlyCharges / ChargePerMonth** — High bills correlate with churn
4. **NumServices** — Fewer services = less stickiness
5. **InternetService (Fiber optic)** — Highest churn among service types

---

## ⚙️ Technical Stack

| Category | Tools |
|---|---|
| Language | Python 3.9+ |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Machine Learning | scikit-learn, XGBoost |
| Class Imbalance | `class_weight='balanced'`, `scale_pos_weight` |
| Model Persistence | joblib |
| Web App | Streamlit *(coming soon)* |

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/ChennaBrindha/Predictive-Analytics-for-Customer-Retention.git
cd Predictive-Analytics-for-Customer-Retention
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline in order
```bash
python preprocessing.py       # Step 1: Clean & encode
python eda.py                 # Step 2: Exploratory analysis
python feature_engineering.py # Step 3: Engineer features
python model.py               # Step 4: Train & compare models
```

### 4. Launch the web app *(coming soon)*
```bash
streamlit run app.py
```

---

## 📦 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
xgboost>=1.7.0
shap>=0.41.0
streamlit>=1.28.0
joblib>=1.2.0
```

Install everything at once:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap streamlit joblib
```

---

## 💡 Key Design Decisions

**Why `class_weight='balanced'` instead of SMOTE?**
`class_weight='balanced'` adjusts the loss function to upweight the minority class automatically.
No synthetic data generation — cleaner and avoids overfitting to synthetic samples.

**Why XGBoost over sklearn Gradient Boosting?**
XGBoost is faster, supports `scale_pos_weight` for native imbalance handling, and is the
industry standard for tabular ML in both competitions and production systems.

**Why stratified train/test split?**
With only 26.5% churn, a random split could produce very different churn ratios in train
vs test. `stratify=y` guarantees both splits preserve the exact same 26.5% ratio.

**Why a separate feature engineering file?**
Separating preprocessing, EDA, feature engineering, and modeling follows professional
MLOps practices — each file has a single responsibility and can be run independently.

---

## 📚 References

- [Nature Scientific Reports 2024 — CCP-Net: Hybrid Neural Network for Customer Churn Prediction](https://www.nature.com/articles/s41598-024-79603-9)
- [IBM Telco Customer Churn Dataset — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [XGBoost Documentation](https://xgboost.readthedocs.io)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

---

## 👤 Author

**Chenna Brindha**
🐙 [GitHub](https://github.com/ChennaBrindha)

---

## 📄 License

This project is licensed under the MIT License.
