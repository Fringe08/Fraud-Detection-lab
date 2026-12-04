"""Data Mining Techniques for Fraud Detection - full lab script.
Run: python Fraud_Detection_Lab.py  (put creditcard.csv alongside; otherwise synthetic data is used)"""
import matplotlib
matplotlib.use('Agg') if __import__('os').environ.get('NO_GUI') else None
def display(x): print(x)

# Data Mining Techniques for Fraud Detection

# Step 1 – Set up the environment and verify versions

# Run once if packages are missing (remove the leading % comment marks):
import sys, platform
print("Python  :", sys.version.split()[0], "|", platform.platform())

import numpy, pandas, sklearn, matplotlib, xgboost
for m in (numpy, pandas, sklearn, matplotlib, xgboost):
    print(f"{m.__name__:12s} {m.__version__}")

# Step 2 – Import libraries

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier)
from sklearn.cluster import KMeans
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Step 3 – Import and explore the dataset

DATA_PATH = "creditcard.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    print("Loaded", DATA_PATH)
else:
    from sklearn.datasets import make_classification
    print(f"{DATA_PATH} not found -> generating synthetic fraud data (same schema).")
    X_syn, y_syn = make_classification(
        n_samples=20000, n_features=28, n_informative=14, n_redundant=4,
        n_clusters_per_class=2, weights=[0.98, 0.02], class_sep=1.2,
        flip_y=0.002, random_state=RANDOM_STATE)
    df = pd.DataFrame(X_syn, columns=[f"V{i}" for i in range(1, 29)])
    rng = np.random.default_rng(RANDOM_STATE)
    df.insert(0, "Time", np.sort(rng.integers(0, 172800, len(df))))
    df["Amount"] = np.round(rng.lognormal(3.5, 1.2, len(df)), 2)
    df["Class"] = y_syn

print("Shape:", df.shape)
df.head()

df.info()
print("\nMissing values per column (total):", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
df.describe().T.head(10)

counts = df["Class"].value_counts()
print(counts)
print(f"Fraud rate: {df['Class'].mean():.4%}")

fig, ax = plt.subplots(figsize=(4, 3))
counts.plot(kind="bar", ax=ax, color=["steelblue", "indianred"])
ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"], rotation=0)
ax.set_title("Class distribution"); ax.set_ylabel("Transactions")
plt.tight_layout(); plt.show()

# Step 4 – Split into training and testing sets, then normalize

X = df.drop(columns="Class")
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("Train:", X_train_s.shape, f"fraud={y_train.mean():.4%}")
print("Test :", X_test_s.shape,  f"fraud={y_test.mean():.4%}")

# Step 5 – Evaluation helper

results = []
roc_data = {}

def evaluate(name, model, Xtr=None, ytr=None, Xte=None, yte=None):
    Xtr = X_train_s if Xtr is None else Xtr
    ytr = y_train   if ytr is None else ytr
    Xte = X_test_s  if Xte is None else Xte
    yte = y_test    if yte is None else yte

    t0 = time.time()
    model.fit(Xtr, ytr)
    fit_s = time.time() - t0

    y_pred = model.predict(Xte)
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(Xte)[:, 1]
    else:
        score = model.decision_function(Xte)

    row = {
        "Model": name,
        "Accuracy":  accuracy_score(yte, y_pred),
        "Precision": precision_score(yte, y_pred, zero_division=0),
        "Recall":    recall_score(yte, y_pred),
        "F1":        f1_score(yte, y_pred),
        "AUC":       roc_auc_score(yte, score),
        "Fit time (s)": fit_s,
    }
    results.append(row)
    fpr, tpr, _ = roc_curve(yte, score)
    roc_data[name] = (fpr, tpr, row["AUC"])

    print(f"== {name} ==")
    print({k: round(v, 4) for k, v in row.items() if k != "Model"})
    print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(yte, y_pred), "\n")
    return model

# Step 6 – Supervised learning models

# 6.1 Logistic Regression

lr = evaluate('Logistic Regression', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))

# 6.2 Decision Tree

dt = evaluate('Decision Tree', DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE))

# 6.3 Naive Bayes

nb = evaluate('Naive Bayes', GaussianNB())

# 6.4 Support Vector Machine

MAX_SVM = 20000
if len(X_train_s) > MAX_SVM:
    idx_f = np.where(y_train.values == 1)[0]
    idx_l = np.where(y_train.values == 0)[0]
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.concatenate([idx_f, rng.choice(idx_l, MAX_SVM - len(idx_f), replace=False)])
    Xs, ys = X_train_s[idx], y_train.values[idx]
    print("SVM trained on subsample:", Xs.shape)
else:
    Xs, ys = X_train_s, y_train
svm = evaluate('SVM (RBF)', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=RANDOM_STATE), Xtr=Xs, ytr=ys)

# 6.5 Neural Network (MLP)

mlp = evaluate('Neural Network (MLP)', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                                                  early_stopping=True, random_state=RANDOM_STATE))

# Step 7 – Ensemble learning

# 7.1 Bagging

bag = evaluate('Bagging', BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE), n_estimators=50, n_jobs=-1, random_state=RANDOM_STATE))

# 7.2 Random Forest (with hyperparameter tuning)

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    param_grid={"n_estimators": [100, 200], "max_depth": [None, 10]},
    scoring="f1", cv=3, n_jobs=-1)
rf_grid.fit(X_train_s, y_train)
print("Best RF params:", rf_grid.best_params_, "| CV F1:", round(rf_grid.best_score_, 4))
rf = evaluate('Random Forest (tuned)', RandomForestClassifier(**rf_grid.best_params_, random_state=RANDOM_STATE, n_jobs=-1))

# 7.3 AdaBoost

ada = evaluate('AdaBoost', AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE))

# 7.4 Gradient Boosting (with hyperparameter tuning)

gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=RANDOM_STATE),
    param_grid={"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3]},
    scoring="f1", cv=3, n_jobs=-1)
gb_grid.fit(X_train_s, y_train)
print("Best GB params:", gb_grid.best_params_, "| CV F1:", round(gb_grid.best_score_, 4))
gb = evaluate('Gradient Boosting (tuned)', GradientBoostingClassifier(**gb_grid.best_params_, random_state=RANDOM_STATE))

# 7.5 XGBoost (with hyperparameter tuning)

xgb_grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
    param_grid={"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, 6]},
    scoring="f1", cv=3, n_jobs=-1)
xgb_grid.fit(X_train_s, y_train)
print("Best XGB params:", xgb_grid.best_params_, "| CV F1:", round(xgb_grid.best_score_, 4))
xgb = evaluate('XGBoost (tuned)', XGBClassifier(**xgb_grid.best_params_, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1))

# Step 8 – Compare all models

res = pd.DataFrame(results).set_index("Model").round(4)
res.sort_values("F1", ascending=False)

plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves – test set"); plt.legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.show()

# Step 9 – Unsupervised learning: K-Means clustering and cluster fraud rates

X_all_s = StandardScaler().fit_transform(X)      # all features, scaled

ks = range(2, 11)
inertias = [KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_all_s).inertia_ for k in ks]
plt.figure(figsize=(5, 3.5))
plt.plot(list(ks), inertias, "o-"); plt.xlabel("k"); plt.ylabel("Inertia"); plt.title("Elbow method")
plt.tight_layout(); plt.show()

K = 5   # choose from the elbow plot (adjust if your elbow differs)
km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(X_all_s)

clustered = df.copy()
clustered["Cluster"] = km.labels_

summary = (clustered.groupby("Cluster")
           .agg(Transactions=("Class", "size"),
                Frauds=("Class", "sum"),
                Fraud_Rate=("Class", "mean"),
                Avg_Amount=("Amount", "mean"))
           .assign(Fraud_Rate_Pct=lambda d: (d["Fraud_Rate"] * 100).round(3))
           .drop(columns="Fraud_Rate"))
print(f"Overall fraud rate: {df['Class'].mean():.3%}")
summary.sort_values("Fraud_Rate_Pct", ascending=False)

fig, ax = plt.subplots(figsize=(6, 3.5))
summary["Fraud_Rate_Pct"].plot(kind="bar", ax=ax, color="indianred")
ax.axhline(df["Class"].mean() * 100, color="k", ls="--", label="Overall rate")
ax.set_ylabel("Fraud rate (%)"); ax.set_title("Fraud rate by K-Means cluster"); ax.legend()
plt.tight_layout(); plt.show()

# Conclusions
