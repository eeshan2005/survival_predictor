import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(r"e:\tech startups\global_tech_startups_2026.csv")

# Print basic info
print("=== Basic Info ===")
print(f"Shape: {df.shape}")
print("\n=== Data Types and Null Values ===")
print(df.info())

# Descriptive stats for numerical features
print("\n=== Numerical Features Summary ===")
print(df.describe())

# Value counts for categorical columns
cat_cols = ['Domain', 'Country', 'Funding_Stage', 'Investor_Tier', 'AI_Adoption_Level', 'Acquisition_Status']
for col in cat_cols:
    print(f"\n=== Value Counts for {col} ===")
    print(df[col].value_counts())
    print(f"Nulls: {df[col].isnull().sum()}")

# Check correlation of numerical features
print("\n=== Correlation Matrix ===")
print(df.select_dtypes(include=[np.number]).corr())
