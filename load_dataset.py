import pandas as pd
df = pd.read_csv("telco_churn_cleaned.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)
print(f'  NaNs remaining: {df.isnull().sum().sum()}')
print(f"\n  Shape  : {df.shape}")
print(f"  Churn  : {df['Churn'].sum()} churned / {len(df)} total ({df['Churn'].mean()*100:.1f}%)")

