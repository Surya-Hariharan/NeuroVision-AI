@echo off
REM NeuroVision AI - Start All Services (Windows)

echo ========================================
echo   NeuroVision AI - Starting Services
echo ========================================
echo.

REM Configuration
set PYTHON_BACKEND_PORT=8000
set EXPRESS_BACKEND_PORT=5000
set MODEL_PATH=results/checkpoints/notebook_training/best_model.pth

REM Check if model exists
if not exist "%MODEL_PATH%" (
    echo [ERROR] Model file not found at %MODEL_PATH%
    echo Please ensure the model is trained and saved correctly.
    echo.
    pause
)

echo [INFO] Starting services...
echo.

REM Start Python ML Backend
echo [1/2] Starting Python ML Backend (FastAPI)...
echo    Port: %PYTHON_BACKEND_PORT%
echo    Model: %MODEL_PATH%
start "Python ML Backend" cmd /k "set MODEL_PATH=%MODEL_PATH% && python -m src.app.main"

REM Wait for Python backend to start
timeout /t 3 /nobreak >nul

REM Start Express Backend
echo [2/2] Starting Express Backend (Node.js)...
echo    Port: %EXPRESS_BACKEND_PORT%
cd frontend
start "Express Backend" cmd /k "npm run dev"
cd ..

echo.
echo ========================================
echo   All Services Started!
echo ========================================
echo.
echo Frontend:     http://localhost:%EXPRESS_BACKEND_PORT%
echo API:          http://localhost:%EXPRESS_BACKEND_PORT%/api
echo ML Backend:   http://localhost:%PYTHON_BACKEND_PORT%
echo API Docs:     http://localhost:%PYTHON_BACKEND_PORT%/docs
echo.
echo Close the terminal windows to stop the services
echo.
pause
