import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv(r"e:\tech startups\global_tech_startups_2026.csv")
df['AI_Adoption_Level'] = df['AI_Adoption_Level'].fillna('None')

# Predict Valuation
features = [
    'Domain', 'Founding_Year', 'Country', 'Funding_Stage',
    'Total_Funding_USD_Millions', 'Revenue_ARR_Millions',
    'Monthly_Burn_Rate_Millions', 'Runway_Months_2024', 'Peak_Headcount_2023',
    'Layoffs_2024_2025', 'Current_Headcount_2026', 'Investor_Tier', 'AI_Adoption_Level'
]

X = df[features].copy()
y = df['Valuation_USD_Millions']

# Encode categorical columns
categorical_cols = ['Domain', 'Country', 'Funding_Stage', 'Investor_Tier', 'AI_Adoption_Level']
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Regressor
reg = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
reg.fit(X_train, y_train)

# Evaluate
y_pred = reg.predict(X_test)
print(f"=== Regression Report for predicting Valuation ===")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test, y_pred):.2f} Million")

# Feature importances
importances = pd.Series(reg.feature_importances_, index=features).sort_values(ascending=False)
print("\n=== Feature Importances ===")
print(importances)
