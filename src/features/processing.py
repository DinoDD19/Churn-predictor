import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from typing import Tuple, List

def create_new_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features and ratios.
    Args:
        df: Input DataFrame
    Returns:
        DataFrame with new features
    """
    df_copy = df.copy()
    
    # Avoid division by zero by adding a small epsilon or handling zeros
    epsilon = 1e-6
    
    # Balance per Product
    df_copy['BalancePerProduct'] = df_copy['Balance'] / (df_copy['NumOfProducts'] + epsilon)
    
    # Tenure to Age Ratio
    df_copy['TenureAgeRatio'] = df_copy['Tenure'] / (df_copy['Age'] + epsilon)
    
    # Credit Score to Age Ratio
    df_copy['CreditScoreAgeRatio'] = df_copy['CreditScore'] / (df_copy['Age'] + epsilon)
    
    # Activity Interaction
    df_copy['ActiveByCreditCard'] = df_copy['HasCrCard'] * df_copy['IsActiveMember']
    
    return df_copy

def get_preprocessor(categorical_cols: List[str], numerical_cols: List[str]) -> ColumnTransformer:
    """
    Create a preprocessor pipeline for numeric and categorical features.
    """
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='passthrough'
    )
    
    return preprocessor

def prepare_data(df: pd.DataFrame, config: dict) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """
    Full data preparation pipeline: cleaning, feature engineering, and splitting.
    """
    # 1. Drop unnecessary columns
    drop_cols = config['data']['drop_cols']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # 2. Feature Engineering
    df = create_new_features(df)
    
    # 3. Separate Target and Features
    target_col = config['data']['target_col']
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col} not found in dataset")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 4. Identify column types for preprocessor
    categorical_cols = config['data']['categorical_cols']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    
    return X, y, categorical_cols, numerical_cols

def split_data(X: pd.DataFrame, y: pd.Series, config: dict) -> Tuple:
    """Split data into train and test sets."""
    test_size = config['data']['test_size']
    random_seed = config['project']['random_seed']
    
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_seed, 
        stratify=y
    )
