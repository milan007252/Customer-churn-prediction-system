# Customer Churn Prediction System

A production-grade machine learning system that predicts customer churn with **0.9933 ROC-AUC** using tuned CatBoost. Features an interactive Streamlit UI for CSV upload and prediction.

## Performance

| Metric | Value |
|--------|-------|
| ROC-AUC | **0.9933** |
| Accuracy | **96.10%** |
| Precision | **95.18%** |
| Recall | **89.84%** |
| F1 Score | **92.43%** |

**Model:** CatBoost (tuned) — `learning_rate=0.05`, `depth=6`, `iterations=200`

## Quick Start

```bash
pip install -r requirements.txt
python train.py          # Train the model (loads data from Hugging Face)
streamlit run app/ui.py  # Launch the web UI
```

Open `http://localhost:8501`, upload `sample_input.csv`, click **Predict**.

## Project Structure

```
├── app/                  # Streamlit UI + FastAPI
│   ├── ui.py             # Streamlit upload-and-predict
│   └── main.py           # FastAPI REST API
├── configs/
│   └── config.yaml       # Training configuration
├── models/               # Trained artifacts
│   ├── churn_model.joblib
│   ├── preprocessing_pipeline.joblib
│   └── model_config.json
├── src/                  # Modular library
│   ├── preprocessing/    # Data loading, cleaning, pipeline
│   ├── features/         # Feature engineering
│   ├── models/           # Training, tuning, SMOTE
│   ├── evaluation/       # Metrics, calibration, SHAP
│   ├── visualization/    # EDA & evaluation plots
│   ├── inference/        # Prediction pipeline
│   └── utils/            # Config, logger, constants
├── tests/                # 12 unit tests
├── reports/              # Plots + model comparison
├── train.py              # Entry point
├── sample_input.csv      # Test data
└── requirements.txt
```

## Dataset

**Telco Customer Churn** (7K+ rows, 52 columns) from Hugging Face. 14 leakage columns dropped. ~27% churn rate.

## Models Compared

| Model | ROC-AUC | Accuracy | F1 |
|-------|---------|----------|-----|
| Logistic Regression | 0.9918 | 96.17% | 92.95% |
| Decision Tree | 0.9209 | 93.40% | 87.78% |
| Random Forest | 0.9866 | 94.89% | 89.97% |
| XGBoost | 0.9885 | 95.74% | 91.85% |
| LightGBM | 0.9910 | 96.31% | 92.92% |
| **CatBoost** | **0.9923** | **96.10%** | **92.50%** |

## Pipeline

1. Load data → drop leakage → fix types → engineer features
2. Auto-detect numerical/binary/categorical columns
3. ColumnTransformer: scale nums, one-hot cats, leave bins
4. SMOTE oversampling for class imbalance
5. Train 6 models → select best (CatBoost)
6. RandomizedSearchCV (5-fold) hyperparameter tuning
7. Evaluate on held-out test set
8. Save model + pipeline + config as artifacts

## API Endpoints (FastAPI)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- `GET /health` — Health check
- `POST /predict` — Single prediction
- `POST /predict/batch` — Batch predictions

## Testing

```bash
python -m pytest tests/ -v    # 12 tests
```

## Tech Stack

Python · scikit-learn · CatBoost · XGBoost · LightGBM · Streamlit · FastAPI · SMOTE · SHAP · Pandas · Matplotlib

---

*Built as part of a weekly MLOps sprint. See `WEEKLY_REPORT.md` for the full progress log.*
