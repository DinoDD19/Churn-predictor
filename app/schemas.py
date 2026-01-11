from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union

class CustomerFeatures(BaseModel):
    CreditScore: int = Field(..., example=619)
    Geography: str = Field(..., example="France")
    Gender: str = Field(..., example="Female")
    Age: int = Field(..., example=42)
    Tenure: int = Field(..., example=2)
    Balance: float = Field(..., example=0.0)
    NumOfProducts: int = Field(..., example=1)
    HasCrCard: int = Field(..., example=1)
    IsActiveMember: int = Field(..., example=1)
    EstimatedSalary: float = Field(..., example=101348.88)

class PredictionResponse(BaseModel):
    churn_probability: float
    is_churn: bool
    risk_level: str

class ExplanationResponse(BaseModel):
    base_value: float
    feature_names: List[str]
    shap_values: List[float]
    data: List[Union[float, int, str]]
