@echo off
title AeroSense AI - Air Quality Prediction
cd /d "%~dp0"
echo ==========================================
echo       AeroSense AI - Air Quality Lab
echo ==========================================
if not exist "models\air_quality_model.joblib" (
    echo Model not found. Training the model first...
    py backend\train_model.py
    if errorlevel 1 (
        echo Model training failed. Check Python and dependencies.
        pause
        exit /b 1
    )
)
echo Starting local web application...
py -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
pause
