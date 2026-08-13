import os
import joblib
import pandas as pd
from features import preprocess_single_input, REV_STATUS_MAP

def load_inference_pipeline(models_dir='models'):
    """
    Loads the trained XGBoost model.
    """
    model_path = os.path.join(models_dir, 'xgboost_classifier.joblib')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run training first.")
    
    model = joblib.load(model_path)
    return model

def predict_startup_outcome(startup_profile, models_dir='models'):
    """
    Predicts the survival/acquisition outcome for a single startup profile.
    """
    model = load_inference_pipeline(models_dir)
    
    # Preprocess raw input dictionary
    X_processed = preprocess_single_input(startup_profile, models_dir)
    
    # Run prediction
    pred_idx = model.predict(X_processed)[0]
    pred_probs = model.predict_proba(X_processed)[0]
    
    # Map index to status name
    pred_status = REV_STATUS_MAP[pred_idx]
    
    # Format probabilities
    prob_dict = {REV_STATUS_MAP[i]: f"{prob * 100:.2f}%" for i, prob in enumerate(pred_probs)}
    
    return pred_status, prob_dict

if __name__ == '__main__':
    print("🔮 Running Sample Inference Predictor...")
    
    # Define two contrasting sample profiles
    
    # Profile 1: A healthy Generative AI startup with strong ARR and funding
    healthy_startup = {
        'Domain': 'Generative AI',
        'Founding_Year': 2021,
        'Country': 'USA',
        'City': 'San Francisco',
        'Funding_Stage': 'Series B',
        'Total_Funding_USD_Millions': 15.0,
        'Valuation_USD_Millions': 120.0,
        'Revenue_ARR_Millions': 12.0,
        'Monthly_Burn_Rate_Millions': 0.4,
        'Runway_Months_2024': 30.0,
        'Peak_Headcount_2023': 60,
        'Layoffs_2024_2025': 0,
        'Current_Headcount_2026': 60,
        'Investor_Tier': 'Tier 1 (e.g. Sequoia, a16z)',
        'AI_Adoption_Level': 'High'
    }
    
    # Profile 2: A struggling Web3/Crypto startup with zero runway, high layoffs, and low funding
    struggling_startup = {
        'Domain': 'Web3/Crypto',
        'Founding_Year': 2021,
        'Country': 'USA',
        'City': 'New York',
        'Funding_Stage': 'Seed',
        'Total_Funding_USD_Millions': 1.5,
        'Valuation_USD_Millions': 8.0,
        'Revenue_ARR_Millions': 0.2,
        'Monthly_Burn_Rate_Millions': 0.8, # Burning cash rapidly
        'Runway_Months_2024': 1.5,         # Tiny runway
        'Peak_Headcount_2023': 50,
        'Layoffs_2024_2025': 42,           # Massive layoffs
        'Current_Headcount_2026': 8,
        'Investor_Tier': 'Tier 3 (Angel/Seed)',
        'AI_Adoption_Level': 'Low'
    }
    
    try:
        # Predict Profile 1
        status, probs = predict_startup_outcome(healthy_startup)
        print("\n--- Startup Profile 1 (Generative AI) ---")
        print(f"Predicted Status: {status}")
        print("Probabilities:")
        for k, v in probs.items():
            print(f"  {k}: {v}")
            
        # Predict Profile 2
        status, probs = predict_startup_outcome(struggling_startup)
        print("\n--- Startup Profile 2 (Struggling Web3/Crypto) ---")
        print(f"Predicted Status: {status}")
        print("Probabilities:")
        for k, v in probs.items():
            print(f"  {k}: {v}")
            
    except Exception as e:
        print(f"\n❌ Error during prediction: {e}")
        print("Make sure you run the training script first: 'python src/train.py'")
