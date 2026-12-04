@echo off
cd /d "%~dp0"
echo Starting HousePrice AI - Smart Property Price Predictor...
python -m streamlit run app.py
pause
