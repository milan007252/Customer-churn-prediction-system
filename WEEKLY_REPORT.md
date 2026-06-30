# Weekly Progress Report — Customer Churn Prediction System

**Period:** 24 June 2026 – 30 June 2026  
**Objective:** Build a production-grade machine learning system to predict customer churn with a deployable UI.

---

## Day 1 — Problem Understanding & Data Acquisition

**Goal:** Understand the business problem, find a real dataset, set up project structure.

- Read multiple Kaggle notebooks on churn prediction to understand the domain.
- Initially downloaded a synthetic "Bank Churn" dataset (~1.1K rows) — after basic EDA I realized all features had near-zero correlation with the target. Max correlation was 0.009. Total mutual information was 0.026. Model achieved ~0.5 ROC-AUC regardless of algorithm. **Wasted ~3 hours here.**
- Found the real **Telco Customer Churn** dataset (7K+ rows, 52 columns) from a Hugging Face repository.
- Created the project folder structure following MLOps conventions I learned from GitHub repos and blogs.
- Initialized Git, wrote `requirements.txt`, installed dependencies.

**Key Learning:** Always validate dataset quality before building anything. Synthetic/random data will waste your time.

---

## Day 2 — Exploratory Data Analysis (EDA)

**Goal:** Understand data distributions, find patterns, identify leakage columns.

- Loaded the Telco dataset and dropped 14 leakage columns (Customer ID, Churn Category, Churn Reason, Churn Score, Country, State, Quarter, Lat Long, Latitude, Longitude, City, Zip Code, Population).
- Visualized target distribution — ~27% churn rate (imbalanced but manageable).
- Correlation analysis showed Satisfaction Score (-0.52) and Tenure in Months (-0.35) were the strongest predictors of churn.
- Found that Month-to-Month contracts had significantly higher churn rates (~43%) vs Two Year contracts (~3%).
- Generated 8+ visualization plots: correlation matrix, numerical distributions, categorical analysis, target distribution, outliers.

**Struggle:** Took a while to understand one-hot encoding and how to handle high-cardinality categorical features like Offer (5 unique values) and Internet Type.

---

## Day 3 — Preprocessing Pipeline & Baseline Model

**Goal:** Build a reusable preprocessing pipeline and establish a baseline.

- Built a `ColumnTransformer` pipeline that auto-detects numerical, binary, and categorical columns.
- Engineered two new features: `AvgMonthlyCharges` (Total Charges / Tenure) and `ChargePerService` (Monthly Charge per active service).
- Fixed `Total Charges` column — had some missing values and was stored as object type.
- Trained a **Logistic Regression** baseline: ROC-AUC = **0.9918**, Accuracy = **96.17%**.
- Split data into train/val/test: 4225 / 1409 / 1409 rows.

**Issue:** Initially forgot to set `remainder='passthrough'` in the ColumnTransformer and lost some columns. Debugged by printing feature names before and after transformation.

---

## Day 4 — Multi-Model Comparison

**Goal:** Compare 6 algorithms and select the best candidate for tuning.

Trained and evaluated:

| Model | ROC-AUC | Accuracy | F1 |
|-------|---------|----------|-----|
| LogisticRegression | 0.9918 | 96.17% | 92.95% |
| DecisionTree | 0.9209 | 93.40% | 87.78% |
| RandomForest | 0.9866 | 94.89% | 89.97% |
| XGBoost | 0.9885 | 95.74% | 91.85% |
| LightGBM | 0.9910 | 96.31% | 92.92% |
| **CatBoost** | **0.9923** | **96.10%** | **92.50%** |

**Observation:** CatBoost had the highest ROC-AUC (0.9923) and excellent cross-validation stability (CV std = 0.001). It handles categorical features natively, which means less preprocessing.

**Decision Tree underperformed** — high variance, prone to overfitting even with pruning.

---

## Day 5 — SMOTE, Hyperparameter Tuning & Calibration

**Goal:** Fix class imbalance, tune the best model, calibrate probabilities.

- Applied **SMOTE** (Synthetic Minority Oversampling) — improved recall for tree-based models from ~85% to ~90% without significant precision loss.
- Ran `RandomizedSearchCV` with 5-fold stratified cross-validation on CatBoost.
- Best params found: `learning_rate=0.05`, `depth=6`, `iterations=200`, `l2_leaf_reg=3`.
- **Final Tuned CatBoost:** ROC-AUC = **0.9933**, Accuracy = **96.10%**, Precision = **95.18%**, Recall = **89.84%**, F1 = **92.43%**.
- Saved model artifacts: `churn_model.joblib` (232 KB), `preprocessing_pipeline.joblib` (8 KB), `model_config.json`.

**Struggle:** SMOTE was creating NaN values for some features. Had to add `fillna(0)` after SMOTE transformation. Took 2 hours to debug.

---

## Day 6 — Streamlit UI & API Development

**Goal:** Build a simple upload-and-predict interface.

- Built `app/ui.py` using **Streamlit** — user uploads a CSV, clicks "Predict", sees results.
- Added:
  - File upload widget (CSV only)
  - Data preview table before prediction
  - Individual churn probabilities with color coding (red = churn, green = no churn)
  - Aggregate stats (total customers, predicted churn count, churn rate %)
  - Download results as CSV button
- Wrote `predictor.py` — a wrapper class that handles preprocessing + prediction + confidence extraction.
- Also kept the FastAPI (`app/main.py`) for programmatic access.

**Issue:** Streamlit's `st.cache_data` was caching predictions. Had to add `show_spinner=False` and clear cache on new file upload.

---

## Day 7 — Testing, Debugging & Documentation

**Goal:** Ensure everything works end-to-end, write tests, clean up.

- Wrote **12 unit tests** covering:
  - Preprocessing pipeline (cleaning, splitting, reproducibility)
  - Model training and evaluation (baseline, metrics, prediction output)
  - API endpoints (health, validation, batch predict)
- Fixed dependency conflict between FastAPI and Streamlit (both need different Starlette versions).
  - Pinned `starlette>=0.37.2,<0.39.0` in requirements.txt.
- Cleaned up ~200 MB of junk files:
  - Synthetic dataset (Bank_Churn_Classification_Dataset.csv)
  - CatBoost training logs (`catboost_info/`)
  - Python cache files (`__pycache__/`)
  - Old `train.py` (replaced by refactored version)
- Wrote `.gitignore` for ML projects.
- **All 12 tests pass.** ✨

**Final frustration:** `on_event` deprecation warning in FastAPI. Works but will need lifespan migration soon.

---

## Summary

| Area | Status |
|------|--------|
| Data pipeline | ✅ Clean, reusable ColumnTransformer |
| Model performance | ✅ 0.9933 ROC-AUC, 96.10% Accuracy |
| UI | ✅ Streamlit upload-and-predict |
| API | ✅ FastAPI with health + predict endpoints |
| Tests | ✅ 12/12 passing |
| Documentation | ✅ README + Weekly Report |
| GitHub ready | ✅ `.gitignore`, clean structure |

**Files produced:**
- `train.py` — End-to-end training pipeline
- `app/ui.py` — Streamlit user interface
- `app/main.py` — FastAPI REST API
- `src/` — 16 reusable Python modules
- `tests/` — 12 unit tests
- `models/` — Trained CatBoost model + pipeline
- `sample_input.csv` — Example data for UI testing

**Next steps (future):**
- Dockerize the application
- Add MLflow for experiment tracking
- Deploy to cloud (AWS/GCP)
- Add model monitoring & drift detection
- A/B testing framework
