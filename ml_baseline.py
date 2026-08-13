import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv(r"e:\tech startups\global_tech_startups_2026.csv")
df['AI_Adoption_Level'] = df['AI_Adoption_Level'].fillna('None')

# Features
features = [
    'Domain', 'Founding_Year', 'Country', 'Funding_Stage',
    'Total_Funding_USD_Millions', 'Valuation_USD_Millions', 'Revenue_ARR_Millions',
    'Monthly_Burn_Rate_Millions', 'Runway_Months_2024', 'Peak_Headcount_2023',
    'Layoffs_2024_2025', 'Current_Headcount_2026', 'Investor_Tier', 'AI_Adoption_Level'
]

X = df[features].copy()
y = df['Acquisition_Status']

# Encode categorical columns
categorical_cols = ['Domain', 'Country', 'Funding_Stage', 'Investor_Tier', 'AI_Adoption_Level']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("=== Classification Report for predicting Acquisition_Status ===")
print(classification_report(y_test, y_pred))

# Feature importances
importances = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\n=== Feature Importances ===")
print(importances)
