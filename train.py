#!/usr/bin/env python
import os, sys, warnings, json
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

import time, joblib

pd.set_option('display.max_columns', None)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Load Data ──
print("=" * 60)
print("LOADING TELCO CUSTOMER CHURN DATASET")
print("=" * 60)

splits = {'train': 'train.csv', 'validation': 'validation.csv', 'test': 'test.csv'}
base = 'hf://datasets/aai510-group1/telco-customer-churn/'

train = pd.read_csv(base + splits['train'])
val = pd.read_csv(base + splits['validation'])
test = pd.read_csv(base + splits['test'])

print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")

# Combine to process together, then re-split
df = pd.concat([train, val, test], ignore_index=True)
print(f"Combined: {df.shape}")

# ── Drop Leakage Columns ──
LEAKAGE_COLS = [
    'Customer ID', 'Customer Status', 'Churn Category', 'Churn Reason',
    'Churn Score', 'Country', 'State', 'Quarter',
    'Lat Long', 'Latitude', 'Longitude', 'City', 'Zip Code', 'Population'
]
df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])
print(f"After dropping leakage cols: {df.shape}")

# ── Fix TotalCharges ──
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
df['Total Charges'] = df['Total Charges'].fillna(0)

# ── Engineer features ──
df['AvgMonthlyCharges'] = df['Total Charges'] / (df['Tenure in Months'] + 1)
df['ChargePerService'] = df['Monthly Charge'] / (df[['Phone Service','Multiple Lines','Online Security',
    'Online Backup','Device Protection Plan','Premium Tech Support','Streaming TV',
    'Streaming Movies','Streaming Music','Unlimited Data']].sum(axis=1) + 1)

# ── Split back ──
train = df.iloc[:len(train)].copy()
val = df.iloc[len(train):len(train)+len(val)].copy()
test = df.iloc[len(train)+len(val):].copy()

X_train, y_train = train.drop(columns=['Churn']), train['Churn']
X_val, y_val = val.drop(columns=['Churn']), val['Churn']
X_test, y_test = test.drop(columns=['Churn']), test['Churn']

print(f"\nSplit: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

# ── Auto-detect column types ──
num_cols = []
cat_cols = []
bin_cols = []
for col in X_train.columns:
    if X_train[col].dtype in (np.int64, np.float64):
        uniq = X_train[col].nunique()
        if uniq == 2:
            bin_cols.append(col)
        elif uniq > 10 or X_train[col].dtype == np.float64:
            num_cols.append(col)
        else:
            cat_cols.append(col)
    else:
        cat_cols.append(col)

print(f"Numerical: {len(num_cols)}, Categorical: {len(cat_cols)}, Binary: {len(bin_cols)}")

# ── Build Pipeline ──
num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False, drop='first'))])
bin_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent'))])

transformers = []
if num_cols: transformers.append(('num', num_pipe, num_cols))
if cat_cols: transformers.append(('cat', cat_pipe, cat_cols))
if bin_cols: transformers.append(('bin', bin_pipe, bin_cols))

preprocessor = ColumnTransformer(transformers, remainder='drop', verbose_feature_names_out=False)

X_train_p = preprocessor.fit_transform(X_train)
X_val_p = preprocessor.transform(X_val)
X_test_p = preprocessor.transform(X_test)

# Get feature names
feat_names = []
for name, _, cols in preprocessor.transformers_:
    if name == 'num':
        feat_names.extend(cols)
    elif name == 'cat':
        enc = preprocessor.named_transformers_[name].named_steps['encoder']
        feat_names.extend(enc.get_feature_names_out(cols))
    elif name == 'bin':
        feat_names.extend(cols)
print(f"Total features: {len(feat_names)}")

joblib.dump(preprocessor, 'models/preprocessing_pipeline.joblib')

# ── Handle Imbalance ──
from imblearn.over_sampling import SMOTE
print(f"\nBefore SMOTE: {X_train_p.shape}, class distribution: {np.bincount(y_train)}")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train_p, y_train)
print(f"After SMOTE: {X_train_res.shape}, class distribution: {np.bincount(y_train_res)}")

# ── Model Comparison ──
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'DecisionTree': DecisionTreeClassifier(random_state=RANDOM_STATE),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    'XGBoost': __import__('xgboost', fromlist=['']).XGBClassifier(n_estimators=200, verbosity=0, random_state=RANDOM_STATE),
    'LightGBM': __import__('lightgbm', fromlist=['']).LGBMClassifier(n_estimators=200, verbose=-1, random_state=RANDOM_STATE),
    'CatBoost': __import__('catboost', fromlist=['']).CatBoostClassifier(n_estimators=200, verbose=0, random_state=RANDOM_STATE),
}

results = []
trained = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    t0 = time.time()
    model.fit(X_train_res, y_train_res)
    train_time = time.time() - t0

    t1 = time.time()
    y_pred = model.predict(X_test_p)
    y_prob = model.predict_proba(X_test_p)[:, 1]
    infer_time = time.time() - t1

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train_p, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)

    metrics = {
        'model': name,
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
        'f1': round(f1_score(y_test, y_pred, zero_division=0), 4),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        'pr_auc': round(average_precision_score(y_test, y_prob), 4),
        'cv_mean': round(cv_scores.mean(), 4),
        'cv_std': round(cv_scores.std(), 4),
        'train_time': round(train_time, 3),
    }
    results.append(metrics)
    trained[name] = model
    print(f"  ROC-AUC: {metrics['roc_auc']} | CV: {metrics['cv_mean']}")

comparison = pd.DataFrame(results).set_index('model')
print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string())
comparison.to_csv('reports/model_comparison.csv')

# ── Select Best ──
best_name = comparison['roc_auc'].idxmax()
print(f"\nBest model: {best_name} (Test ROC-AUC: {comparison.loc[best_name, 'roc_auc']})")

# ── Hyperparameter Tuning ──
print("\n" + "=" * 60)
print(f"TUNING {best_name}")
print("=" * 60)

if best_name == 'XGBoost':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
    }
    best_estimator = __import__('xgboost', fromlist=['']).XGBClassifier(verbosity=0, random_state=RANDOM_STATE)
elif best_name == 'LightGBM':
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [-1, 5, 10, 15],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [15, 31, 63],
        'subsample': [0.6, 0.8, 1.0],
    }
    best_estimator = __import__('lightgbm', fromlist=['']).LGBMClassifier(verbose=-1, random_state=RANDOM_STATE)
elif best_name == 'RandomForest':
    param_grid = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }
    best_estimator = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
elif best_name == 'CatBoost':
    param_grid = {
        'iterations': [100, 200, 300],
        'depth': [4, 6, 8, 10],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'l2_leaf_reg': [1, 3, 5, 10],
    }
    best_estimator = __import__('catboost', fromlist=['']).CatBoostClassifier(verbose=0, random_state=RANDOM_STATE)
else:
    param_grid = {'C': [0.001, 0.01, 0.1, 1, 10]}
    best_estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
search = RandomizedSearchCV(best_estimator, param_grid, n_iter=30, cv=cv,
                            scoring='roc_auc', n_jobs=-1, random_state=RANDOM_STATE)
search.fit(X_train_p, y_train)

print(f"Best params: {search.best_params_}")
print(f"Best CV: {search.best_score_:.4f}")

y_pred_t = search.predict(X_test_p)
y_prob_t = search.predict_proba(X_test_p)[:, 1]
roc_auc_t = roc_auc_score(y_test, y_prob_t)
print(f"Tuned Test ROC-AUC: {roc_auc_t:.4f}")
print(f"Tuned Accuracy: {accuracy_score(y_test, y_pred_t):.4f}")

final_model = search.best_estimator_

# ── Feature Importance ──
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)
from sklearn.inspection import permutation_importance
perm = permutation_importance(final_model, X_val_p, y_val, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
imp_idx = np.argsort(perm.importances_mean)[::-1][:20]
print(f"{'Feature':40s} {'Importance':>10s}")
print("-" * 50)
for idx in imp_idx:
    print(f"{feat_names[idx]:40s} {perm.importances_mean[idx]:>10.4f}")

# ── Classification Report ──
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred_t, target_names=['No Churn', 'Churn']))

cm = confusion_matrix(y_test, y_pred_t)
print(f"Confusion Matrix:\n{cm}")

# ── Save ──
joblib.dump(final_model, 'models/churn_model.joblib')
config = {
    'model_name': best_name,
    'best_params': search.best_params_,
    'metrics': {
        'roc_auc': round(roc_auc_t, 4),
        'accuracy': round(accuracy_score(y_test, y_pred_t), 4),
        'precision': round(precision_score(y_test, y_pred_t, zero_division=0), 4),
        'recall': round(recall_score(y_test, y_pred_t, zero_division=0), 4),
        'f1': round(f1_score(y_test, y_pred_t, zero_division=0), 4),
    },
    'features': feat_names,
}
with open('models/model_config.json', 'w') as f:
    json.dump(config, f, indent=2)

print("\n" + "=" * 60)
print(f"DONE! Best model: {best_name}")
print(f"Final Test ROC-AUC: {roc_auc_t:.4f}")
print(f"Final Test Accuracy: {accuracy_score(y_test, y_pred_t):.4f}")
print("=" * 60)
