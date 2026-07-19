"""
Customer Churn Prediction
Trains and benchmarks Logistic Regression, Random Forest, and XGBoost
on the IBM Telco Customer Churn dataset, with SMOTE for class imbalance.

Run:  python train.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

RANDOM_STATE = 42

# ---------- 1. Load & clean ----------
df = pd.read_csv("Telco-Customer-Churn.csv")
print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

# TotalCharges has blank strings for brand-new customers -> coerce and fill
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)
print(f"Churn rate: {df['Churn'].mean():.1%}  (class imbalance)")

# ---------- 2. Feature engineering ----------
# Engineered features beyond the raw columns
df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 100],
                           labels=["0-1yr", "1-2yr", "2-4yr", "4yr+"])
services = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
df["NumServices"] = df[services].apply(lambda r: (r == "Yes").sum(), axis=1)
df["IsMonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
df["HasAutoPay"] = df["PaymentMethod"].str.contains("automatic").astype(int)

# One-hot encode categoricals
X = pd.get_dummies(df.drop(columns=["Churn"]), drop_first=True)
y = df["Churn"]
print(f"Feature matrix after encoding: {X.shape[1]} features")

# ---------- 3. Split & scale ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------- 4. Baseline (no SMOTE) vs SMOTE ----------
baseline = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
baseline.fit(X_train_s, y_train)
base_recall = recall_score(y_test, baseline.predict(X_test_s))
print(f"\nBaseline LR (no SMOTE)  recall on churners: {base_recall:.1%}")

smote = SMOTE(random_state=RANDOM_STATE)
X_res, y_res = smote.fit_resample(X_train_s, y_train)
print(f"After SMOTE: {len(y_res)} training rows, churn balanced to {y_res.mean():.0%}")

# ---------- 5. Benchmark three models ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4,
                             eval_metric="logloss", random_state=RANDOM_STATE),
}

print(f"\n{'Model':<22}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>7}")
results = {}
for name, model in models.items():
    model.fit(X_res, y_res)
    preds = model.predict(X_test_s)
    results[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
    }
    r = results[name]
    print(f"{name:<22}{r['accuracy']:>9.1%}{r['precision']:>10.1%}{r['recall']:>9.1%}{r['f1']:>7.1%}")

best = max(results, key=lambda k: results[k]["f1"])
print(f"\nBest model by F1: {best} ({results[best]['f1']:.1%})")
print(f"SMOTE recall lift on churners: {base_recall:.1%} -> {results[best]['recall']:.1%}")

# ---------- 6. Top churn drivers ----------
import warnings; warnings.filterwarnings("ignore")
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns).nlargest(8)
print("\nTop churn drivers (Random Forest importance):")
for feat, imp in importances.items():
    print(f"  {feat:<40}{imp:.3f}")

print("\nFull report for best model:")
best_preds = models[best].predict(X_test_s)
print(classification_report(y_test, best_preds, target_names=["Stayed", "Churned"]))
