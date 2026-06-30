RANDOM_STATE = 42
TARGET_COL = "Churn"

NUMERICAL_FEATURES = [
    "Tenure in Months", "Monthly Charge", "Total Charges",
    "Avg Monthly GB Download", "Avg Monthly Long Distance Charges",
    "CLTV", "Number of Dependents", "Number of Referrals",
    "Satisfaction Score", "Total Extra Data Charges",
    "Total Long Distance Charges", "Total Refunds", "Total Revenue",
    "AvgMonthlyCharges", "ChargePerService",
]

CATEGORICAL_FEATURES = [
    "Contract", "Gender", "Internet Type", "Offer",
    "Payment Method", "Streaming Movies", "Streaming Music", "Streaming TV",
]

BINARY_FEATURES = [
    "Dependents", "Device Protection Plan", "Internet Service",
    "Married", "Multiple Lines", "Online Backup", "Online Security",
    "Paperless Billing", "Partner", "Phone Service",
    "Premium Tech Support", "Referred a Friend", "Senior Citizen",
    "Under 30", "Unlimited Data",
]

LEAKAGE_COLS = [
    "Customer ID", "Customer Status", "Churn Category", "Churn Reason",
    "Churn Score", "Country", "State", "Quarter", "Lat Long",
    "Latitude", "Longitude", "City", "Zip Code", "Population",
]

DROP_COLS = []

IMBALANCE_METHODS = {
    "smote": "SMOTE",
    "adasyn": "ADASYN",
    "random_under": "RandomUnderSampler",
    "random_over": "RandomOverSampler",
}

MODEL_REGISTRY = {
    "LogisticRegression": {
        "class": "sklearn.linear_model.LogisticRegression",
        "params": {
            "C": [0.001, 0.01, 0.1, 1, 10, 100],
            "solver": ["liblinear", "lbfgs"],
            "penalty": ["l2"],
            "class_weight": [None, "balanced"],
        },
    },
    "DecisionTree": {
        "class": "sklearn.tree.DecisionTreeClassifier",
        "params": {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
    },
    "RandomForest": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "params": {
            "n_estimators": [100, 200, 300, 500],
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced", "balanced_subsample"],
        },
    },
    "XGBoost": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.6, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "scale_pos_weight": [1, 2, 3, 5],
        },
    },
    "LightGBM": {
        "class": "lightgbm.LGBMClassifier",
        "params": {
            "n_estimators": [100, 200, 300],
            "max_depth": [-1, 5, 10, 15],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "num_leaves": [15, 31, 63, 127],
            "subsample": [0.6, 0.8, 1.0],
            "class_weight": [None, "balanced"],
        },
    },
    "CatBoost": {
        "class": "catboost.CatBoostClassifier",
        "params": {
            "iterations": [100, 200, 300],
            "depth": [4, 6, 8, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "l2_leaf_reg": [1, 3, 5, 10],
            "border_count": [32, 64, 128],
            "verbose": [0],
        },
    },
}
