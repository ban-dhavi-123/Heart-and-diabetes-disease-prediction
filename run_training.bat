@echo off
REM Batch script to train all models on Windows

echo ========================================
echo Dual Disease AI Prediction System
echo Model Training Script
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Install/Update requirements
echo Installing dependencies...
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo.

REM Run training script
echo Starting model training...
echo This may take 5-10 minutes...
echo.
python train_all_models.py

echo.
echo ========================================
echo Training completed!
echo ========================================
echo.
echo You can now run the Streamlit app with: run_app.bat
echo.

pause
