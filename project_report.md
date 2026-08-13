# Startup Survival & Outcome Predictor: Detailed Project Report

This report provides an end-to-end overview of the **Startup Survival & Outcome Predictor** project. It translates the technical machine learning model, data features, and evaluation metrics into business insights readable by anyone.

---

## 🎯 1. Project Goal (The "Why")

In the high-risk world of tech startups, over **80% of companies fail** within their first few years. For venture capitalists (VCs), startup founders, and employees, predicting whether a startup will thrive, get acquired, fail, or achieve an IPO is a multi-billion dollar question.

**The Aim**: Build an automated Machine Learning pipeline using [global_tech_startups_2026.csv](file:///e:/tech%20startups/global_tech_startups_2026.csv) to analyze a startup’s profile (funding, cash burn rate, team size, layoffs, domain, and AI adoption) and predict its ultimate fate (`Independent`, `Closed`, `Acquired`, `Acquired (Fire Sale)`, or `IPO`).

---

## 📂 2. What We Built (File Structure)

We created a modular project directory under `e:\tech startups\`:
1. **[requirements.txt](file:///e:/tech%20startups/requirements.txt)**: Configures the required Python libraries.
2. **[src/features.py](file:///e:/tech%20startups/src/features.py)**: The "translator." Cleans data, fills missing information, encodes text labels into numbers, and engineers key financial ratios.
3. **[src/train.py](file:///e:/tech%20startups/src/train.py)**: The "teacher." Trains the XGBoost machine learning model, balances the rare outcomes (like IPOs), evaluates performance, and saves visualizations.
4. **[src/predict.py](file:///e:/tech%20startups/src/predict.py)**: The "predictor." Runs new startup data through the trained model to predict their chances of survival.
5. **[exploration.ipynb](file:///e:/tech%20startups/exploration.ipynb)**: The "visualizer." An interactive notebook where you can run cells and view graphs inline inside the Antigravity IDE.

---

## 💡 3. Key Business Insights from the Data

Before training our AI model, we performed exploratory data analysis and uncovered three major trends:

### Insight A: The Web3/Crypto Distress Signal
* While most tech sectors (like ClimateTech or EdTech) show a stable shutdown rate of around **17%**, the **Web3/Crypto** sector is highly volatile.
* **48.1%** of all Web3 startups in the dataset have shut down (`Closed`).
* An additional **29.6%** were sold off at a loss (`Acquired (Fire Sale)`).
* In total, **77.7%** of Web3 startups entered distress, compared to only **18.3%** in Generative AI.

### Insight B: The "30% Staff Cut" Threshold
* Startups that went on to be sold in a fire sale shrank their teams by **64.3%** on average from their peak headcount.
* Startups that went bankrupt (`Closed`) shrank their teams by **28.7%** on average.
* Healthy, active, or IPO-bound startups maintained stable team sizes with less than **10%** variation.
* **Takeaway**: If a startup cuts more than 30% of its workforce, it is statistically entering the danger zone.

### Insight C: Valuation vs. Funding
* A startup's valuation is heavily tied to its funding history and revenue. The ratio of `Valuation / Total Funding` remains stable for healthy startups but declines dramatically for struggling companies.

---

## 🧠 4. The Machine Learning Model Explained

We trained a **Gradient Boosting Classifier (XGBoost)**. In simple terms, XGBoost builds a series of decision trees where each new tree corrects the mistakes of the previous one.

### The "Accuracy vs. Real-World Value" Trade-off
If we train a model without adjustments, it will achieve **68% accuracy** but have **0% recall for IPOs and Acquired companies**. Why? Because 62% of startups in our data are `Independent`, so the AI learns to cheat by guessing "Independent" for everyone. 

To solve this, we applied **class balancing** (giving extra weight to rare events):
- **Resulting Accuracy**: **40.0%**
- **Why this is better**: The model is now highly sensitive to danger. It correctly flags **80.0% of all Fire Sales (`Recall = 0.80`)** and **21% of all IPOs**, which is incredibly valuable for investors trying to spot risks or big winners early.

### Most Critical Predictors (Feature Importances)
According to the model, the top features determining startup outcomes are:
1. **`Current_Headcount_2026`**: Current team size compared to peak.
2. **`Valuation_USD_Millions`**: The market valuation.
3. **`Revenue_ARR_Millions`**: Yearly recurring revenue.
4. **`Total_Funding_USD_Millions`**: Total venture funding raised.

---

## 🔮 5. Running Predictions (The Inference Test)

To demonstrate the model, we ran predictions on two contrasting startups in **[src/predict.py](file:///e:/tech%20startups/src/predict.py)**:

### Test Case 1: Healthy Generative AI Startup
* **Profile**: Raised $15M, valued at $120M, making $12M ARR, 30 months of runway left, 0 layoffs.
* **AI Prediction**: **Independent** (Thriving/Active)
* **Probability Breakdown**:
  - `Independent`: **32.61%**
  - `IPO`: **29.21%** (Very high chance of a public offering!)
  - `Acquired`: **22.26%**
  - `Closed`: **15.88%**
  - `Acquired (Fire Sale)`: **0.04%**

### Test Case 2: Struggling Web3 Startup
* **Profile**: Raised $1.5M, valued at $8M, making $200k ARR, only 1.5 months of cash left, cut 42 out of 50 employees (84% layoff rate).
* **AI Prediction**: **Acquired (Fire Sale)** (Distress acquisition)
* **Probability Breakdown**:
  - `Acquired (Fire Sale)`: **68.34%** (Extremely high risk of a distressed sale)
  - `Closed`: **31.50%** (High risk of outright bankruptcy)
  - `IPO/Acquired/Independent`: **< 0.20%**

---

## 🏁 6. Conclusion & Next Steps

This project successfully builds an early-warning system for startup health. It can spot a distressed startup (Fire Sale risk) with **80% sensitivity** and distinguish healthy, growing companies.

### Future Enhancements:
1. **More Data**: Integrate macroeconomic indicators (interest rates, funding rounds velocity).
2. **Threshold Tuning**: Tune probability thresholds depending on whether the user is a VC (wants to avoid failure) or a Recruiter (wants to find growing companies).
3. **Advanced Oversampling**: Test SMOTE (Synthetic Minority Over-sampling Technique) to increase prediction accuracy on the rare `IPO` class.
