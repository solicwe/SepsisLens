@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
setlocal
cd /d "%~dp0" || exit /b 1

if not exist "app.py" (
    echo SepsisLens: app.py was not found beside Start.bat.
    pause
    exit /b 1
)

set "PYTHON_BIN="
set "PYTHON_ARGS="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_BIN=%~dp0.venv\Scripts\python.exe"
    goto check_dependencies
)
if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_BIN=%~dp0venv\Scripts\python.exe"
    goto check_dependencies
)
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_BIN=py"
    set "PYTHON_ARGS=-3"
    goto check_dependencies
)
python -c "import sys; assert sys.version_info.major == 3" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_BIN=python"
    goto check_dependencies
)
echo Python 3 was not found. Install 64-bit Python from https://www.python.org/
echo Then follow WINDOWS_README_TH.md and run Start.bat again.
pause
exit /b 1

:check_dependencies
"%PYTHON_BIN%" %PYTHON_ARGS% -c "import streamlit, pandas, numpy, sklearn, xgboost, joblib, plotly, yaml" >nul 2>&1
if errorlevel 1 (
    echo Required packages are missing or cannot be imported.
    echo Install them with this command:
    echo "%PYTHON_BIN%" %PYTHON_ARGS% -m pip install -r "%~dp0requirements.txt"
    echo See WINDOWS_README_TH.md for setup instructions.
    pause
    exit /b 1
)

echo Starting SepsisLens. Use the localhost URL shown below.
echo Press Ctrl+C in this window to stop the server.
"%PYTHON_BIN%" %PYTHON_ARGS% "%~dp0run_monitor.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo SepsisLens exited with code %RESULT%. Review the messages above.
    pause
)
exit /b %RESULT%
