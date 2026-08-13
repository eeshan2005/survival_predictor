import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# Target label mapping
STATUS_MAP = {
    'Independent': 0,
    'Closed': 1,
    'Acquired': 2,
    'Acquired (Fire Sale)': 3,
    'IPO': 4
}
REV_STATUS_MAP = {v: k for k, v in STATUS_MAP.items()}

def engineer_features(df):
    """
    Cleans data and engineers features for modeling.
    """
    df = df.copy()
    
    # Fill AI Adoption Level missing values with 'None'
    df['AI_Adoption_Level'] = df['AI_Adoption_Level'].fillna('None')
    
    # 1. Headcount Decline Ratio (from peak 2023 to current 2026)
    df['Headcount_Decline_Ratio'] = (df['Peak_Headcount_2023'] - df['Current_Headcount_2026']) / (df['Peak_Headcount_2023'] + 1e-5)
    
    # 2. Layoff Ratio
    df['Layoff_Ratio'] = df['Layoffs_2024_2025'] / (df['Peak_Headcount_2023'] + 1e-5)
    
    # 3. Burn Rate to Total Funding Ratio
    df['Burn_to_Funding_Ratio'] = df['Monthly_Burn_Rate_Millions'] / (df['Total_Funding_USD_Millions'] + 1e-5)
    
    # 4. Valuation to Funding Multiple
    df['Valuation_Multiple'] = df['Valuation_USD_Millions'] / (df['Total_Funding_USD_Millions'] + 1e-5)
    
    # 5. Company Age in 2026
    df['Age'] = 2026 - df['Founding_Year']
    
    return df

def prepare_data(csv_path, save_encoders_dir='models'):
    """
    Loads raw CSV, engineers features, encodes categoricals, and returns splits.
    """
    df = pd.read_csv(csv_path)
    df = engineer_features(df)
    
    # Define features and target
    feature_cols = [
        'Domain', 'Founding_Year', 'Country', 'Funding_Stage',
        'Total_Funding_USD_Millions', 'Valuation_USD_Millions', 'Revenue_ARR_Millions',
        'Monthly_Burn_Rate_Millions', 'Runway_Months_2024', 'Peak_Headcount_2023',
        'Layoffs_2024_2025', 'Current_Headcount_2026', 'Investor_Tier', 'AI_Adoption_Level',
        'Headcount_Decline_Ratio', 'Layoff_Ratio', 'Burn_to_Funding_Ratio',
        'Valuation_Multiple', 'Age'
    ]
    
    X = df[feature_cols].copy()
    y = df['Acquisition_Status'].map(STATUS_MAP)
    
    # Create save directory for encoders if it doesn't exist
    if not os.path.exists(save_encoders_dir):
        os.makedirs(save_encoders_dir)
        
    # Encode categorical columns
    categorical_cols = ['Domain', 'Country', 'Funding_Stage', 'Investor_Tier', 'AI_Adoption_Level']
    encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
        # Save each encoder for inference
        joblib.dump(le, os.path.join(save_encoders_dir, f'{col}_encoder.joblib'))
        
    # Split into train and test sets (stratified to handle class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, feature_cols

def preprocess_single_input(raw_input_dict, load_encoders_dir='models'):
    """
    Preprocesses a single raw dictionary input for inference.
    """
    # Convert to DataFrame
    df = pd.DataFrame([raw_input_dict])
    df = engineer_features(df)
    
    # Encode categoricals using saved encoders
    categorical_cols = ['Domain', 'Country', 'Funding_Stage', 'Investor_Tier', 'AI_Adoption_Level']
    for col in categorical_cols:
        encoder_path = os.path.join(load_encoders_dir, f'{col}_encoder.joblib')
        if os.path.exists(encoder_path):
            le = joblib.load(encoder_path)
            # Handle unseen categories gracefully
            val = str(df.loc[0, col])
            if val not in le.classes_:
                # If unseen, map to the most common or first class
                df[col] = le.transform([le.classes_[0]])[0]
            else:
                df[col] = le.transform([val])[0]
        else:
            raise FileNotFoundError(f"Encoder not found at {encoder_path}. Run training first.")
            
    feature_cols = [
        'Domain', 'Founding_Year', 'Country', 'Funding_Stage',
        'Total_Funding_USD_Millions', 'Valuation_USD_Millions', 'Revenue_ARR_Millions',
        'Monthly_Burn_Rate_Millions', 'Runway_Months_2024', 'Peak_Headcount_2023',
        'Layoffs_2024_2025', 'Current_Headcount_2026', 'Investor_Tier', 'AI_Adoption_Level',
        'Headcount_Decline_Ratio', 'Layoff_Ratio', 'Burn_to_Funding_Ratio',
        'Valuation_Multiple', 'Age'
    ]
    
    return df[feature_cols]
