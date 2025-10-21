@echo off
REM Batch script to run the Streamlit application on Windows

echo ========================================
echo Dual Disease AI Prediction System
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

REM Run Streamlit app
echo Starting Streamlit application...
echo.
echo The app will open in your browser at http://localhost:8501
echo Press Ctrl+C to stop the server
echo.
streamlit run app/streamlit_app.py

pause
