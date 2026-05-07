@echo off
echo ============================================
echo   PSX AI Quality Filter - Full Pipeline
echo ============================================
echo.

echo [1/5] Installing dependencies...
pip install pandas numpy scipy openpyxl scikit-learn xgboost shap matplotlib streamlit plotly 2>nul
echo.

echo [2/5] Running data pipeline...
python pipeline.py
if %errorlevel% neq 0 (
    echo ERROR: pipeline.py failed!
    pause
    exit /b 1
)
echo.

echo [3/5] Training models...
python train_model.py
if %errorlevel% neq 0 (
    echo ERROR: train_model.py failed!
    pause
    exit /b 1
)
echo.

echo [4/5] Generating SHAP explanations...
python explain_model.py
if %errorlevel% neq 0 (
    echo ERROR: explain_model.py failed!
    pause
    exit /b 1
)
echo.

echo [5/5] Generating 2024 forecasts...
python forecast_2024.py
if %errorlevel% neq 0 (
    echo ERROR: forecast_2024.py failed!
    pause
    exit /b 1
)
echo.

echo ============================================
echo   All pipeline steps complete!
echo   Launching Streamlit dashboard...
echo ============================================
streamlit run app.py
pause
