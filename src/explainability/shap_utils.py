import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, Any

def get_explainer(model, X_train: pd.DataFrame):
    """
    Initialize SHAP explainer based on model type.
    """
    # For Tree-based models (XGB, RF)
    if hasattr(model, "feature_importances_"):
        return shap.TreeExplainer(model)
    # For Linear models
    else:
        return shap.LinearExplainer(model, X_train)

def get_explanation(explainer, instance: Any, feature_names: list) -> Dict[str, Any]:
    """
    Get SHAP values for a single instance.
    """
    shap_values = explainer.shap_values(instance)
    
    # Handle list input (some classifiers return list for each class)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] # Positive class
    
    # If input was 2D (1 sample), output is 2D. Take first row.
    if len(shap_values.shape) == 2 and shap_values.shape[0] == 1:
        shap_values = shap_values[0]
        
    # Get base value
    base_value = explainer.expected_value
    if isinstance(base_value, np.ndarray) or isinstance(base_value, list):
        if len(base_value) > 1:
            base_value = base_value[1]
        else:
            base_value = base_value[0]
            
    # Normalize data for JSON response (handle dataframe or numpy)
    data_values = instance
    if hasattr(instance, "values"):
        data_values = instance.values
    if hasattr(data_values, "ndim") and data_values.ndim == 2:
        data_values = data_values[0]
        
    explanation = {
        "base_value": float(base_value),
        "shap_values": shap_values.tolist() if hasattr(shap_values, "tolist") else shap_values,
        "feature_names": feature_names,
        "data": data_values.tolist() if hasattr(data_values, "tolist") else data_values
    }
    return explanation

def save_global_importance_plot(explainer, X: pd.DataFrame, filepath: str):
    """Save summary plot."""
    shap_values = explainer.shap_values(X)
    
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
