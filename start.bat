@echo off
echo ==========================================
echo   SaaS Churn Predictor - Startup Script
echo ==========================================

REM Check if Python is installed
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo Error: Python is not installed or not in PATH.
    pause
    exit /b
)

echo.
echo [1/3] Checking Dependencies...
pip install -r requirements.txt

echo.
echo [2/3] Checking Model Artifacts...
IF NOT EXIST "models\best_model.pkl" (
    echo Model not found. Running training pipeline...
    python run_pipeline.py
) ELSE (
    echo Model found. Skipping training.
)

echo.
echo [3/3] Starting API Server...
echo -
echo App will be running at: http://localhost:8000
echo Documentation at:      http://localhost:8000/docs
echo -
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
