import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import joblib

# Import feature prep module
from features import prepare_data, STATUS_MAP, REV_STATUS_MAP

def train_model(csv_path, save_dir='models', plots_dir='plots'):
    """
    Trains an XGBoost multiclass model using Stratified K-Fold cross validation,
    evaluates performance, saves evaluation plots, and saves the trained model.
    """
    print("🚀 Preparing dataset and engineering features...")
    X_train, X_test, y_train, y_test, feature_names = prepare_data(csv_path, save_dir)
    
    # Ensure directories exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
        
    print(f"Dataset Split: Train={X_train.shape[0]} samples, Test={X_test.shape[0]} samples")
    
    # 1. Stratified K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []
    
    print("\n🏋️ Starting 5-Fold Stratified Cross Validation...")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        # Slice train and validation sets
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
        
        # Calculate sample weights to address class imbalance
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_tr)
        
        # Initialize XGBClassifier
        model = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            objective='multi:softprob',
            num_class=len(STATUS_MAP),
            random_state=42,
            n_jobs=-1
        )
        
        # Fit model
        model.fit(X_tr, y_tr, sample_weight=sample_weights)
        
        # Predict on validation fold
        val_preds = model.predict(X_val)
        acc = accuracy_score(y_val, val_preds)
        fold_accuracies.append(acc)
        print(f"   Fold {fold} Accuracy: {acc:.4f}")
        
    print(f"Mean CV Accuracy: {np.mean(fold_accuracies):.4f} +/- {np.std(fold_accuracies):.4f}")
    
    # 2. Train Final Model on the entire training set
    print("\n⚡ Training final model on full training set...")
    final_sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    
    final_model = XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=6,
        objective='multi:softprob',
        num_class=len(STATUS_MAP),
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X_train, y_train, sample_weight=final_sample_weights)
    
    # 3. Evaluate on unseen test set
    print("\n🔍 Evaluating model on holdout test set...")
    test_preds = final_model.predict(X_test)
    
    target_names = [REV_STATUS_MAP[i] for i in range(len(STATUS_MAP))]
    
    # Print report
    print("\n=== Classification Report ===")
    print(classification_report(y_test, test_preds, target_names=target_names))
    
    # 4. Save Confusion Matrix Plot
    cm = confusion_matrix(y_test, test_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title('Startup Outcome Confusion Matrix')
    plt.tight_layout()
    cm_path = os.path.join(plots_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"📈 Confusion matrix plot saved to {cm_path}")
    
    # 5. Save Feature Importance Plot
    importances = final_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
    plt.title('Feature Importances in predicting Startup Survival')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature Name')
    plt.tight_layout()
    feat_path = os.path.join(plots_dir, 'feature_importance.png')
    plt.savefig(feat_path)
    plt.close()
    print(f"📈 Feature importance plot saved to {feat_path}")
    
    # 6. Save the final model
    model_path = os.path.join(save_dir, 'xgboost_classifier.joblib')
    joblib.dump(final_model, model_path)
    print(f"💾 Trained model saved to {model_path}")
    
if __name__ == '__main__':
    csv_path = r"e:\tech startups\global_tech_startups_2026.csv"
    train_model(csv_path)
