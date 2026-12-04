# Fraud Detection Lab

A complete data mining and machine learning lab for detecting fraudulent transactions using supervised, ensemble, and unsupervised methods.

## Overview

The project explores fraud data, applies stratified train/test splitting and feature scaling, compares multiple classifiers, tunes selected ensemble models, and uses K-Means clustering to identify fraud-concentrated groups.

When `creditcard.csv` is unavailable, the lab automatically generates a synthetic 20,000-row dataset with the same `Time`, `V1`-`V28`, `Amount`, and `Class` schema.

## Models

### Supervised learning

- Logistic Regression
- Decision Tree
- Gaussian Naive Bayes
- Support Vector Machine with RBF kernel
- Neural Network (MLP)

### Ensemble learning

- Bagging
- Random Forest with Grid Search
- AdaBoost
- Gradient Boosting with Grid Search
- XGBoost with Grid Search

### Unsupervised learning

- K-Means clustering with an elbow plot and cluster-level fraud-rate analysis

## Repository files

- `Fraud_Detection_Lab (2).ipynb` - interactive notebook with analysis, training, tuning, and plots
- `Fraud_Detection_Lab.py` - equivalent executable Python script
- `supervised_results.csv` - supervised model metrics
- `ensemble_results.csv` - ensemble model metrics
- `kmeans_fraud_rates.csv` - cluster fraud-rate summary

## Requirements

- Python 3.10 or newer
- NumPy
- pandas
- scikit-learn
- Matplotlib
- XGBoost
- Jupyter, if using the notebook

Install dependencies:

```bash
python -m pip install numpy pandas scikit-learn matplotlib xgboost jupyter
```

## Run the notebook

Open `Fraud_Detection_Lab (2).ipynb` in VS Code or Jupyter and run all cells.

## Run the script

Place a real `creditcard.csv` in the project directory, or let the script generate synthetic data:

```bash
python Fraud_Detection_Lab.py
```

## Dataset

For real-world evaluation, download the **Credit Card Fraud Detection** dataset from Kaggle and save it as `creditcard.csv` in this directory. The dataset contains a binary `Class` column where `1` represents fraud and `0` represents a legitimate transaction.

## Evaluation

Metrics include accuracy, precision, recall, F1 score, and ROC-AUC. Recall and F1 are especially important because fraudulent transactions are rare.

## License

Add a license if you intend to distribute or reuse this project publicly.
