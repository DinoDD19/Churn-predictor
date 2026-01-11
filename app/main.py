from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import uvicorn
import os

from app.schemas import CustomerFeatures, PredictionResponse, ExplanationResponse
from src.data.loader import load_config
from src.features.processing import create_new_features
from src.explainability.shap_utils import get_explainer, get_explanation

# Global Variables
model = None
explainer = None
config = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load Model and Config on Startup
    global model, explainer, config
    
    try:
        config = load_config()
        model_path = config['paths']['best_model_path']
        
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"Model loaded from {model_path}")
            
            # Initialize Explainer (We need X_train for linear, or just model for Tree)
            # For simplicity, using TreeExplainer on the classifier step if possible
            # Note: Pipeline makes this tricky. We typically explain the Classifier part 
            # and need transformed input.
            
            # Access the classifier step
            # Pipeline steps: preprocessor -> smote -> classifier (but Pipeline doesn't store smote usually unless ImbPipeline?)
            # Joblib saved the ImbPipeline.
            
            # To explain, we need to apply preprocessing manually to the input 
            # and then pass to classifier's explainer.
            pass
        else:
            print(f"Warning: Model not found at {model_path}. Train model first.")
            
    except Exception as e:
        print(f"Error loading model: {e}")
    
    yield
    
    # Cleanup
    pass

from fastapi.responses import FileResponse

app = FastAPI(title="SaaS Churn Predictor", lifespan=lifespan)

@app.get("/")
async def read_index():
    return FileResponse('index.html')

@app.get("/index.html")
async def read_index_explicit():
    return FileResponse('index.html')

@app.get("/explanation.html")
async def read_explanation():
    return FileResponse('explanation.html')

@app.get("/status.html")
async def read_status():
    return FileResponse('status.html')

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input to DataFrame
        data_dict = features.dict()
        df = pd.DataFrame([data_dict])
        
        # processing.py handles feature engineering inside prepare_data usually, 
        # but our pipeline expects raw-ish data AND does encoding/scaling.
        # But wait, `create_new_features` was manual in `processing.py`.
        # The training pipeline config uses `preprocessor` which does scaling/encoding.
        # It DOES NOT include `create_new_features` unless we added a FunctionTransformer.
        # In `train.py`, we called `prepare_data` BEFORE `fit`. 
        # So the model expects `ActiveByCreditCard` etc. to BE PRESENT.
        
        # We must apply feature engineering here!
        df_processed = create_new_features(df)
        
        # Predict
        prob = model.predict_proba(df_processed)[0, 1]
        
        # Threshold (hardcoded or loaded from metrics)
        threshold = 0.5 
        # Ideally load from metrics.json
        
        return {
            "churn_probability": prob,
            "is_churn": bool(prob >= threshold),
            "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain", response_model=ExplanationResponse)
def explain(features: CustomerFeatures):
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Preprocess input
        data_dict = features.dict()
        df = pd.DataFrame([data_dict])
        df_processed = create_new_features(df)
        
        # The pipeline is: preprocessor -> smote (ignored in predict) -> classifier
        # We need to transform the data using the preprocessor step
        
        preprocessor = model.named_steps['preprocessor']
        classifier = model.named_steps['classifier']
        
        X_transformed = preprocessor.transform(df_processed)
        
        # Feature names after one-hot encoding
        # This is tricky with ColumnTransformer. 
        # We'll simplisticly try to get names or just use indices if hard.
        try:
            feature_names = preprocessor.get_feature_names_out()
        except:
            feature_names = [f"Feature {i}" for i in range(X_transformed.shape[1])]
            
        # Explainer initialization (should cache this ideally)
        # Using TreeExplainer for XGB/RF
        import shap
        explainer = shap.TreeExplainer(classifier)
        
        # Pass the 2D array (1 sample, N features) to handle shape requirements
        explanation = get_explanation(explainer, X_transformed, feature_names)
        
        return explanation
        
    except Exception as e:
        # Fallback for non-tree models or errors
        print(f"Explain error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
