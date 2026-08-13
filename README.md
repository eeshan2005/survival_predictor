# 🚀 Startup Survival & Outcome Predictor

An end-to-end Machine Learning pipeline and interactive web dashboard built to predict startup survival and acquisition outcomes (`Independent`, `Closed`, `Acquired`, `Acquired (Fire Sale)`, or `IPO`) based on financial health, runway, burn rate, and headcount dynamics.

---

## 💡 Key Highlights & Insights
- **Predictive Power**: Utilizes an **XGBoost** multiclass classifier optimized with **balanced class weighting** to handle highly imbalanced startup data.
- **Distress Early Warning**: Capable of detecting distressed acquisitions (`Recall = 80.0%` for Fire Sales) and identifying warning thresholds (such as cash runway < 3 months or team downsizing > 30%).
- **Interactive Visualizations**: Includes Plotly bar charts and metric indicator displays.

---

## 📁 Repository Structure
```bash
├── src/
│   ├── features.py          # Data cleaning, feature engineering, and label encoding
│   ├── train.py             # K-Fold training pipeline, K-Fold CV, and model save
│   └── predict.py           # Command-line prediction script for custom inputs
├── models/                  # Exported joblib models and categorical label encoders
├── plots/                   # Saved model evaluation figures (confusion matrix, importances)
├── requirements.txt         # Required Python packages
├── app.py                   # Streamlit web application dashboard
├── inputs_guide.md          # Beginner-friendly guide to startup metrics
├── project_report.md        # Detailed project overview and non-technical business report
└── exploration.ipynb        # Jupyter notebook for local interactive plotting
```

---

## 🛠️ Installation & Setup

Follow these steps to set up the project locally:

### 1. Create and Activate a Virtual Environment
```bash
# Create environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate environment (Windows CMD)
.venv\Scripts\activate.bat
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 Running the Project

### Phase A: Train the Model (Required)
Train the XGBoost model on the startup dataset, run cross-validation, and generate baseline plots:
```bash
python src/train.py
```

### Phase B: Launch the Web Dashboard
Launch the local Streamlit server to interact with the model:
```bash
streamlit run app.py
```

### Phase C: Command-Line Test
Run pre-loaded inference test profiles:
```bash
python src/predict.py
```

---

## 📈 Model Performance & Evaluation
Due to the heavy class imbalance in the startup ecosystem (where the majority of startups remain active/independent), we adjusted the training loss function with balanced sample weighting. 

* **Overall CV Accuracy**: 40.0%
* **Fire Sale Detection (Recall)**: **80.0%** (flags 4 out of 5 failing companies).
* **IPO Detection (Recall)**: **21.0%** (vs. 0% in standard models).
* **Most Predictive Features**:
  1. Current Headcount
  2. Company Valuation
  3. Annual Recurring Revenue (ARR)
  4. Total Funding Raised

---

## 📖 Beginners Guide
Are you new to venture capital terminology? Check out **[inputs_guide.md](file:///e:/tech%20startups/inputs_guide.md)** for a clear explanation of what terms like **ARR**, **Monthly Burn**, **Runway**, and **Valuation** mean in plain English.
