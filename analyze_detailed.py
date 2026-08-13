import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(r"e:\tech startups\global_tech_startups_2026.csv")

# Fill AI_Adoption_Level NaNs with 'None' if they represent none
df['AI_Adoption_Level'] = df['AI_Adoption_Level'].fillna('None')

print("=== Mean Numerical Metrics by Acquisition Status ===")
numerical_cols = [
    'Total_Funding_USD_Millions', 'Valuation_USD_Millions', 
    'Revenue_ARR_Millions', 'Monthly_Burn_Rate_Millions', 
    'Runway_Months_2024', 'Peak_Headcount_2023', 
    'Layoffs_2024_2025', 'Current_Headcount_2026'
]
print(df.groupby('Acquisition_Status')[numerical_cols].mean().round(2))

print("\n=== Mean Numerical Metrics by Domain ===")
print(df.groupby('Domain')[numerical_cols].mean().round(2))

print("\n=== Crosstab of Domain and Acquisition Status ===")
print(pd.crosstab(df['Domain'], df['Acquisition_Status'], normalize='index').round(3) * 100)

print("\n=== Crosstab of AI Adoption Level and Acquisition Status ===")
print(pd.crosstab(df['AI_Adoption_Level'], df['Acquisition_Status'], normalize='index').round(3) * 100)

print("\n=== Crosstab of Funding Stage and Acquisition Status ===")
print(pd.crosstab(df['Funding_Stage'], df['Acquisition_Status'], normalize='index').round(3) * 100)

print("\n=== Distribution of Valuation-to-Funding Ratio ===")
df['Valuation_to_Funding'] = df['Valuation_USD_Millions'] / (df['Total_Funding_USD_Millions'] + 1e-5)
print(df.groupby('Acquisition_Status')['Valuation_to_Funding'].describe())

print("\n=== Headcount Decline and Layoffs vs Acquisition Status ===")
df['Headcount_Decline'] = (df['Peak_Headcount_2023'] - df['Current_Headcount_2026']) / (df['Peak_Headcount_2023'] + 1e-5)
print(df.groupby('Acquisition_Status')['Headcount_Decline'].mean())
