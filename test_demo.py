import requests
import json
import pandas as pd

# Sample Customer Data (High Churn Risk Scenario)
# Low activity, only 1 product, France
sample_customer = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 0,  # Inactive member
    "EstimatedSalary": 101348.88
}

def print_section(title):
    print("\n" + "="*50)
    print(f" {title} ")
    print("="*50 + "\n")

def test_predict():
    print_section("Testing /predict Endpoint")
    url = "http://localhost:8000/predict"
    print(f"POST {url}")
    print(f"Input: {json.dumps(sample_customer, indent=2)}")
    
    try:
        response = requests.post(url, json=sample_customer)
        response.raise_for_status()
        result = response.json()
        print("\nResponse:")
        print(json.dumps(result, indent=2))
        return result
    except Exception as e:
        print(f"Error: {e}")
        return None

def test_explain():
    print_section("Testing /explain Endpoint (SHAP)")
    url = "http://localhost:8000/explain"
    print(f"POST {url}")
    
    try:
        response = requests.post(url, json=sample_customer)
        response.raise_for_status()
        result = response.json()
        
        print("\nResponse Summary:")
        print(f"Base Value (Average Model Output): {result.get('base_value'):.4f}")
        
        # Show top 3 contributing features
        shap_values = result.get('shap_values', [])
        feature_names = result.get('feature_names', [])
        
        if len(shap_values) == len(feature_names):
            # Sort by absolute impact
            contributions = sorted(zip(feature_names, shap_values), key=lambda x: abs(x[1]), reverse=True)
            
            print("\nTop 5 Driving Features:")
            for name, val in contributions[:5]:
                direction = "Increases Risk (+)" if val > 0 else "Decreases Risk (-)"
                print(f"  {name:<25}: {val:+.4f} ({direction})")
        
    except Exception as e:
        print(f"Error: {e}")
        try:
            print(response.text)
        except:
            pass

if __name__ == "__main__":
    print("Running Live API Test on localhost:8000...")
    test_predict()
    test_explain()
