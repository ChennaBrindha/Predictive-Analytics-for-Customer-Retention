"""
#importing all necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#loading the dataset
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

#print(df.head())

#printing categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns
print("Categorical columns:",categorical_cols)

#printing numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
print("Numerical columns:",numerical_cols)

#now removing the customer id column as it is not useful for our analysis
df.drop('customerID',axis=1,inplace=True)

#checking for missing values and printinf data types of the columns
print(df.info())
#print(df.isnull().sum())

#now converting the gender column to numerical values
df['gender']=df['gender'].map({'Male':1,'Female':0})

#converting the total charges column to numerical values
df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')


#converting all the other categorical columns to numerical values using one hot encoding
df = pd.get_dummies(df,drop_first=True)
print(df.head())

print(df.info())
"""

# ============================================================
#  CUSTOMER CHURN ANALYSIS — EDA & PREPROCESSING
#  Dataset: Telco Customer Churn (Kaggle)
# ============================================================




import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Plot style ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0a0f1e", "axes.facecolor": "#111827",
    "axes.edgecolor":   "#1e2d45", "axes.labelcolor": "#94a3b8",
    "xtick.color":      "#64748b", "ytick.color":     "#64748b",
    "text.color":       "#e2e8f0", "grid.color":      "#1e2d45",
    "grid.linestyle":   "--",      "grid.alpha":      0.5,
    "axes.titlecolor":  "#e2e8f0", "axes.titlesize":  12,
    "axes.titleweight": "bold",
})
COLORS = ["#ef4444","#10b981","#38bdf8","#818cf8","#f59e0b"]

# ════════════════════════════════════════════════════════════
#  STEP 1 — LOAD DATA
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  STEP 1 — LOADING DATASET")
print("="*55)

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(f"\n  Raw shape     : {df.shape}")
print(f"  Columns       : {list(df.columns)}")
print(f"  Data types    :\n{df.dtypes}")

# ════════════════════════════════════════════════════════════
#  STEP 2 — INITIAL INSPECTION
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  STEP 2 — INITIAL INSPECTION")
print("="*55)

# Identify column types BEFORE any changes
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols   = df.select_dtypes(include=['int64','float64']).columns.tolist()

print(f"\n  Categorical columns ({len(categorical_cols)}):\n  {categorical_cols}")
print(f"\n  Numerical columns ({len(numerical_cols)}):\n  {numerical_cols}")

# NOTE: TotalCharges is 'object' (string) not float — has blank spaces
print(f"\n  TotalCharges dtype : {df['TotalCharges'].dtype}  ← string, needs conversion")
print(f"\n  Missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# ════════════════════════════════════════════════════════════
#  STEP 3 — DATA CLEANING
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  STEP 3 — DATA CLEANING")
print("="*55)

# 3a. Drop customerID — unique identifier, no predictive value
df.drop('customerID', axis=1, inplace=True)
print("\n  ✓ Dropped customerID")

# 3b. Fix TotalCharges — blank strings → NaN → fill with median
#     (blank rows are new customers with tenure=0, so median is safe)
# These are tenure=0 customers, so TotalCharges should logically = MonthlyCharges
df['TotalCharges'] = df.apply(
    lambda row: row['MonthlyCharges'] if pd.isnull(row['TotalCharges']) else row['TotalCharges'],
    axis=1
)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 3c. Encode target column: Yes → 1, No → 0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print(f"  ✓ Churn encoded  →  0=Retained, 1=Churned")
print(f"  ✓ Churn rate     :  {df['Churn'].mean()*100:.1f}%")

# 3d. Encode gender
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
print(f"  ✓ Gender encoded →  Male=1, Female=0")

# 3e. One-hot encode remaining categoricals (drop_first avoids multicollinearity)
before_cols = df.shape[1]
df = pd.get_dummies(df, drop_first=True)
after_cols  = df.shape[1]
print(f"  ✓ One-hot encoding: {before_cols} → {after_cols} columns")

# 3f. Convert bool columns to int (needed for sklearn)
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)
print(f"  ✓ Bool columns converted to int ({len(bool_cols)} columns)")

print(f"\n  Final shape   : {df.shape}")
print(f"\n  Final dtypes summary:")
print(df.dtypes.value_counts())
print(f"\n  First 3 rows:")
print(df.head(3).to_string())

print("Data Type of colunsn after cleaning:",df.dtypes)
#print(df.isnull().sum())
#handling missing values in total charges column by filling them with median value of the column
#before filling let me just check outliers in the total charges column
plt.figure(figsize=(8,5))
sns.boxplot(x=df['TotalCharges'])
plt.title('Boxplot of Total Charges')
plt.savefig('total_charges_boxplot.png', bbox_inches='tight', dpi=150, facecolor='#0a0f1e')
plt.close()
plt.show()

#using iqr method to find outliers in total charges column
Q1 = df["TotalCharges"].quantile(0.25)
Q3 = df["TotalCharges"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df["TotalCharges"]<lower_bound) | (df["TotalCharges"]>upper_bound)]
#less than lower bound is an outlier and higher than upper bound is an outlier
print("Number of outliers in Total Charges column:",len(outliers))
#you can fill the missing values with any central tendency ,but i'm using mode here
df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)


#After observing the correlation matrix gender has absolutely 0 correlation diff,so dropping correlation matrix
df.drop('gender',axis=1,inplace=True)

print('gender' in df.columns)


# ════════════════════════════════════════════════════════════
#  STEP 4 — EDA VISUALIZATIONS
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  STEP 4 — EXPLORATORY DATA ANALYSIS")
print("="*55)

# ── Plot 1: Core distributions ─────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor="#0a0f1e")
fig.suptitle("Telco Churn — EDA Overview", fontsize=15, fontweight="bold", y=0.98)

# Churn count
ax = axes[0,0]
vals  = df['Churn'].value_counts()
bars  = ax.bar(['Retained (0)','Churned (1)'], vals.values,
               color=["#10b981","#ef4444"], alpha=0.85, width=0.5, edgecolor="none")
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+20,
            str(b.get_height()), ha='center', fontweight='bold', fontsize=12)
ax.set_title("Churn Distribution"); ax.set_ylabel("Count"); ax.grid(axis='x', alpha=0)

# Tenure distribution
ax = axes[0,1]
ax.hist(df[df.Churn==0]['tenure'], bins=25, color='#10b981', alpha=0.7, label='Retained')
ax.hist(df[df.Churn==1]['tenure'], bins=25, color='#ef4444', alpha=0.7, label='Churned')
ax.set_title("Tenure Distribution"); ax.set_xlabel("Months"); ax.legend()

# Monthly charges
ax = axes[0,2]
ax.hist(df[df.Churn==0]['MonthlyCharges'], bins=25, color='#10b981', alpha=0.7, label='Retained')
ax.hist(df[df.Churn==1]['MonthlyCharges'], bins=25, color='#ef4444', alpha=0.7, label='Churned')
ax.set_title("Monthly Charges Distribution"); ax.set_xlabel("USD"); ax.legend()

# Contract type churn rate (use encoded columns)
ax = axes[1,0]
# Reconstruct contract churn rates from encoded columns
contract_rates = {
    'Month-to-month': df[df['Contract_Two year']==0][df['Contract_One year']==0]['Churn'].mean()*100,
    'One year':        df[df['Contract_One year']==1]['Churn'].mean()*100,
    'Two year':        df[df['Contract_Two year']==1]['Churn'].mean()*100,
}
bars2 = ax.bar(contract_rates.keys(), contract_rates.values(),
               color=['#ef4444','#f59e0b','#10b981'], alpha=0.85, edgecolor="none")
for b in bars2:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f"{b.get_height():.1f}%", ha='center', fontweight='bold')
ax.set_title("Churn Rate by Contract Type"); ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis='x', labelsize=9)

# Tenure vs Monthly Charges scatter
ax = axes[1,1]
ax.scatter(df[df.Churn==0]['tenure'], df[df.Churn==0]['MonthlyCharges'],
           c='#10b981', alpha=0.25, s=12, label='Retained')
ax.scatter(df[df.Churn==1]['tenure'], df[df.Churn==1]['MonthlyCharges'],
           c='#ef4444', alpha=0.45, s=12, label='Churned')
ax.set_title("Tenure vs Monthly Charges"); ax.set_xlabel("Tenure"); ax.set_ylabel("Charges ($)")
ax.legend()




# ── Plot 2: Churn rates across key features ────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5), facecolor="#0a0f1e")
fig2.suptitle("Churn Rate by Key Features", fontsize=15, fontweight="bold")

# Senior Citizen
ax = axes2[0]
sc = {
    'Non-Senior': df[df['SeniorCitizen']==0]['Churn'].mean()*100,
    'Senior':     df[df['SeniorCitizen']==1]['Churn'].mean()*100,
}
bars3 = ax.bar(sc.keys(), sc.values(), color=['#38bdf8','#818cf8'], alpha=0.85, edgecolor="none")
for b in bars3:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f"{b.get_height():.1f}%", ha='center', fontweight='bold')
ax.set_title("Senior Citizen vs Churn"); ax.set_ylabel("Churn Rate (%)")

#removing Partner_Yes and Dependents_Yes columns as they are not useful for our analysis
df.drop(['Partner_Yes','Dependents_Yes'], axis=1, inplace=True)


# Internet Service churn
ax = axes2[1]
inet = {
    'DSL':         df[df['InternetService_Fiber optic']==0][df['InternetService_No']==0]['Churn'].mean()*100,
    'Fiber optic': df[df['InternetService_Fiber optic']==1]['Churn'].mean()*100,
    'No Internet': df[df['InternetService_No']==1]['Churn'].mean()*100,
}
bars4 = ax.bar(inet.keys(), inet.values(),
               color=['#f59e0b','#ef4444','#10b981'], alpha=0.85, edgecolor="none")
for b in bars4:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f"{b.get_height():.1f}%", ha='center', fontweight='bold')
ax.set_title("Internet Service vs Churn"); ax.set_ylabel("Churn Rate (%)")

# Paperless billing
ax = axes2[2]
pb = {
    'Paper Billing':     df[df['PaperlessBilling_Yes']==0]['Churn'].mean()*100,
    'Paperless Billing': df[df['PaperlessBilling_Yes']==1]['Churn'].mean()*100,
}
bars5 = ax.bar(pb.keys(), pb.values(), color=['#10b981','#ef4444'], alpha=0.85, edgecolor="none")
for b in bars5:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f"{b.get_height():.1f}%", ha='center', fontweight='bold')
ax.set_title("Paperless Billing vs Churn"); ax.set_ylabel("Churn Rate (%)")

plt.tight_layout()
plt.savefig('eda_churn_by_features.png', bbox_inches='tight', dpi=150, facecolor='#0a0f1e')
plt.close()
print("  ✓ Saved eda_churn_by_features.png")

# ════════════════════════════════════════════════════════════
#  STEP 5 — SAVE CLEANED DATA
# ════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  STEP 5 — SAVE CLEANED DATASET")
print("="*55)

df.to_csv('telco_churn_cleaned.csv', index=False)
print(f"\n  ✓ Cleaned dataset saved → telco_churn_cleaned.csv")
print(f"  ✓ Shape  : {df.shape}")
print(f"  ✓ Churn  : {df['Churn'].sum()} churned / {len(df)} total ({df['Churn'].mean()*100:.1f}%)")
print(f"\n  Ready for model training!")
print("="*55 + "\n")


#correlation heatmap for remaining features
plt.figure(figsize=(18,13))
corr = df.corr()
sns.heatmap(corr, cmap='coolwarm', annot=True, fmt='.2f',
            annot_kws={'size':9}, linewidths=0.5, linecolor='#0a0f1e',
            cbar_kws={'shrink':0.8})
plt.title("Correlation Heatmap (All Features)")
plt.tick_params(axis='x', rotation=45, labelsize=8)
plt.tick_params(axis='y', rotation=0,  labelsize=8)
plt.tight_layout()
plt.savefig('eda_correlation_heatmap.png', bbox_inches='tight', dpi=150, facecolor='#0a0f1e')
plt.close()
print("  ✓ Saved eda_correlation_heatmap.png")
