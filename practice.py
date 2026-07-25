"""
import matplotlib.pyplot as plt
#python -m pip install matplotlib
import seaborn as sns
plt.plot([1,2,3,4],[1,4,9,16])
#plt.show()

data = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]
sns.heatmap(data,vmin=0, vmax=10,cmap="YlGnBu", annot=True,center=True,robust=True,fmt="d",linewidths=0.5,linecolor="black")
plt.show()

"""

#implementing logistic regression model to predict customer churn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd
df = pd.read_csv("telco_churn_cleaned.csv")

x = df.drop(columns=['Churn'])
y = df['Churn']
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

#model will predict the probability of churn for each customer in the test set





from imblearn.over_sampling import SMOTE
#before using smote the count how many customers are churned and how many are not churned
print("Before SMOTE")
print(y.value_counts())

sm = SMOTE(random_state=42)
x_train_smote,y_train_smote = sm.fit_resample(x_train,y_train)
print("After SMOTE")
print(f" Non - Churned customers: {sum(y_train_smote==0)}")
print(f"Churned customers: {sum(y_train_smote==1)}")

