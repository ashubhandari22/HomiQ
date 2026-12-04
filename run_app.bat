@echo off
cd /d "%~dp0"
echo Starting HomiQ - Smart Property Price Predictor...
python -m streamlit run app.py
pause
