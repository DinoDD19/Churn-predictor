import pandas as pd
import joblib
import os
import argparse
from typing import Dict, Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV

from src.data.loader import load_config, load_data
from src.features.processing import prepare_data, split_data, get_preprocessor
from src.evaluation.metrics import calculate_metrics, save_metrics, plot_confusion_matrix, find_optimal_threshold

def get_model(algo: str, config: Dict[str, Any]):
    """Initialize model with config parameters."""
    params = config['models'][algo]
    if algo == 'logistic_regression':
        return LogisticRegression(**params, random_state=config['project']['random_seed'])
    elif algo == 'random_forest':
        return RandomForestClassifier(**params, random_state=config['project']['random_seed'])
    elif algo == 'xgboost':
        # Adjust params for XGBoost if needed
        return XGBClassifier(**params, random_state=config['project']['random_seed'])
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

def train():
    # 1. Load Config
    config = load_config()
    print("Configuration loaded.")

    # 2. Data Loading
    df = load_data(config)
    
    # 3. Preparation & Splitting
    X, y, cat_cols, num_cols = prepare_data(df, config)
    X_train, X_test, y_train, y_test = split_data(X, y, config)
    
    # 4. Define Preprocessor
    preprocessor = get_preprocessor(cat_cols, num_cols)
    
    # 5. Define Models to Train
    models_to_train = ['logistic_regression', 'random_forest', 'xgboost']
    results = {}
    best_score = -1
    best_model_name = ""
    best_pipeline = None
    
    os.makedirs(config['paths']['models_dir'], exist_ok=True)
    
    for algo in models_to_train:
        print(f"\nTraining {algo}...")
        
        # Build Pipeline: Preprocessor -> SMOTE -> Model
        clf = get_model(algo, config)
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=config['project']['random_seed'])),
            ('classifier', clf)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        print(f"Metrics for {algo}: {metrics}")
        results[algo] = metrics
        
        # Track Best Model
        if metrics[config['training']['scoring']] > best_score:
            best_score = metrics[config['training']['scoring']]
            best_model_name = algo
            best_pipeline = pipeline

    print(f"\nBest Model: {best_model_name} with {config['training']['scoring']} = {best_score}")
    
    # 6. Save Best Model
    save_path = config['paths']['best_model_path']
    joblib.dump(best_pipeline, save_path)
    print(f"Best model saved to {save_path}")
    
    # 7. Final Evaluation on Test Set with Best Model
    y_prob_best = best_pipeline.predict_proba(X_test)[:, 1]
    
    # Threshold Tuning
    best_thresh, optimal_cost = find_optimal_threshold(y_test, y_prob_best)
    print(f"Optimal Threshold: {best_thresh:.2f}")
    
    # Save Metrics
    final_metrics = results[best_model_name]
    final_metrics['optimal_threshold'] = float(best_thresh)
    final_metrics['best_model'] = best_model_name
    save_metrics(final_metrics, config['paths']['metrics_path'])
    
    # Plot Confusion Matrix
    cm_path = os.path.join(config['paths']['models_dir'], 'confusion_matrix.png')
    plot_confusion_matrix(y_test, (y_prob_best >= best_thresh).astype(int), cm_path)

if __name__ == "__main__":
    train()
