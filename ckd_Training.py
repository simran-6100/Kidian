# import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import pickle

# load the data
df = pd.read_csv('kidney_disease.csv')

# Data Preprocessing
df.drop('id', axis=1, inplace=True)

# Encoding categorical variables
df[['htn','dm','cad','pe','ane']] = df[['htn','dm','cad','pe','ane']].replace(to_replace={'yes':1,'no':0})
df[['rbc','pc']] = df[['rbc','pc']].replace(to_replace={'normal':0,'abnormal':1})
df[['ba','pcc']] = df[['ba','pcc']].replace(to_replace={'notpresent':0,'present':1})
df[['appet']] = df[['appet']].replace(to_replace={'good':1,'poor':0,'no':np.nan})
df["classification"] = [1 if i == "ckd" else 0 for i in df["classification"]]

# Convert to numeric and handle errors
for col in ['pcv', 'wc', 'rc', 'dm', 'cad']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Drop some features as per original script's logic for training set X
# X = df2.drop(['classification', 'sg', 'appet', 'rc', 'pcv', 'hemo', 'sod'], axis = 1)
# But we need a consistent set of features for the pickle.
# Let's look at mySite.py's x_test:
# x_test = [age,bp,al,su,rbc,pc,pcc,ba,bgr,bu,sc,pot,wc,htn,dm,cad,pe,ane]
# 18 features.

features = ['age', 'bp', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'pot', 'wc', 'htn', 'dm', 'cad', 'pe', 'ane']
X = df[features]
y = df['classification']

# Handle missing values using KNNImputer as hinted by the original imports
imputer = KNNImputer(n_neighbors=5)
X_imputed = imputer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)

# Train RandomForestClassifier
RandomForestClassifierModel = RandomForestClassifier(criterion='gini', n_estimators=20, max_depth=2, random_state=33)
RandomForestClassifierModel.fit(X_train, y_train)

# Save the model
with open('kidney.pkl', 'wb') as f:
    pickle.dump(RandomForestClassifierModel, f)

print("Model saved successfully as kidney.pkl")
