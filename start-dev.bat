@echo off
echo Starting NeuroVision AI Services...
echo.

cd /d "%~dp0"

echo Starting ML Backend (FastAPI)...
set KMP_DUPLICATE_LIB_OK=TRUE
set MODEL_PATH=results/checkpoints/notebook_training/best_model.pth
start "ML Backend" cmd /k "python -m src.app.main"
timeout /t 3 >nul

echo Starting Express Backend...
start "Express Backend" cmd /k "cd backend && npm run dev"
timeout /t 3 >nul

echo Starting Frontend (Vite)...
start "Frontend" cmd /k "cd frontend && npm run dev"

echo.
echo All services started!
echo Frontend:     http://localhost:5173
echo Express API:  http://localhost:5000/api
echo ML Backend:   http://localhost:8000
echo.
pause
