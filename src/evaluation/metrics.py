import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    f1_score, 
    precision_score, 
    recall_score, 
    confusion_matrix,
    classification_report
)
import os
import pandas as pd
import numpy as np

def calculate_metrics(y_true, y_pred, y_prob) -> dict:
    """
    Calculate various classification metrics.
    """
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred))
    }
    return metrics

def save_metrics(metrics: dict, filepath: str):
    """Save metrics to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)

def plot_confusion_matrix(y_true, y_pred, filepath: str):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath)
    plt.close()

def find_optimal_threshold(y_true, y_prob, cost_fp=1, cost_fn=5):
    """
    Find optimal threshold based on cost.
    cost_fp: Cost of False Positive (Intervening with a customer who wasn't going to churn)
    cost_fn: Cost of False Negative (Customer churns without intervention)
    """
    thresholds = np.linspace(0, 1, 101)
    costs = []
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = (fp * cost_fp) + (fn * cost_fn)
        costs.append(cost)
        
    optimal_idx = np.argmin(costs)
    return thresholds[optimal_idx], costs[optimal_idx]
