import os
import sys

def main():
    print("Starting Churn Prediction Pipeline...")
    
    # Add project root to path
    sys.path.append(os.getcwd())
    
    # 1. Run Training
    print("\n[Step 1] Running Training Pipeline...")
    from src.models.train import train
    train()
    
    # 2. Verify Output
    print("\n[Step 2] Verifying Model Artifacts...")
    expected_files = [
        "models/best_model.pkl",
        "models/metrics.json",
        "models/confusion_matrix.png"
    ]
    
    missing = [f for f in expected_files if not os.path.exists(f)]
    if missing:
        print(f"Error: Missing files: {missing}")
        sys.exit(1)
    else:
        print("Success: All artifacts generated.")

    print("\nPipeline Completed Successfully.")
    print("To start the API, run: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload")

if __name__ == "__main__":
    main()
