# NeuroVision AI - Start All Services
# This script starts both the Python ML backend and Node.js Express backend

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  NeuroVision AI - Starting Services" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Configuration
$PYTHON_BACKEND_PORT = 8000
$EXPRESS_BACKEND_PORT = 5000
$MODEL_PATH = "results/checkpoints/notebook_training/best_model.pth"

# Check if model exists
if (-Not (Test-Path $MODEL_PATH)) {
    Write-Host "❌ Error: Model file not found at $MODEL_PATH" -ForegroundColor Red
    Write-Host "   Please ensure the model is trained and saved correctly." -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to continue anyway or Ctrl+C to abort"
}

# Function to check if port is in use
function Test-Port {
    param($Port)
    $connection = Test-NetConnection -ComputerName localhost -Port $Port -WarningAction SilentlyContinue -InformationLevel Quiet
    return $connection
}

# Check if ports are available
Write-Host "🔍 Checking ports..." -ForegroundColor Yellow
if (Test-Port $PYTHON_BACKEND_PORT) {
    Write-Host "⚠️  Warning: Port $PYTHON_BACKEND_PORT is already in use" -ForegroundColor Yellow
    Write-Host "   Python ML backend may already be running or port is blocked" -ForegroundColor Yellow
}

if (Test-Port $EXPRESS_BACKEND_PORT) {
    Write-Host "⚠️  Warning: Port $EXPRESS_BACKEND_PORT is already in use" -ForegroundColor Yellow
    Write-Host "   Express backend may already be running or port is blocked" -ForegroundColor Yellow
}

Write-Host ""

# Start Python ML Backend
Write-Host "🐍 Starting Python ML Backend (FastAPI)..." -ForegroundColor Green
Write-Host "   Port: $PYTHON_BACKEND_PORT" -ForegroundColor Gray
Write-Host "   Model: $MODEL_PATH" -ForegroundColor Gray

$env:MODEL_PATH = $MODEL_PATH
$pythonJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    $env:MODEL_PATH = $using:MODEL_PATH
    python -m src.app.main
}

Write-Host "   ✓ Python backend started (Job ID: $($pythonJob.Id))" -ForegroundColor Green
Write-Host ""

# Wait a moment for Python backend to start
Start-Sleep -Seconds 3

# Start Express Backend
Write-Host "🚀 Starting Express Backend (Node.js)..." -ForegroundColor Green
Write-Host "   Port: $EXPRESS_BACKEND_PORT" -ForegroundColor Gray
Write-Host "   Frontend: http://localhost:$EXPRESS_BACKEND_PORT" -ForegroundColor Gray

Set-Location frontend
$expressJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD\frontend
    npm run dev
}

Write-Host "   ✓ Express backend started (Job ID: $($expressJob.Id))" -ForegroundColor Green
Write-Host ""

# Display status
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  🎉 All Services Started!" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "🌐 Frontend:     http://localhost:$EXPRESS_BACKEND_PORT" -ForegroundColor White
Write-Host "🔌 API:          http://localhost:$EXPRESS_BACKEND_PORT/api" -ForegroundColor White
Write-Host "🧠 ML Backend:   http://localhost:$PYTHON_BACKEND_PORT" -ForegroundColor White
Write-Host "📖 API Docs:     http://localhost:$PYTHON_BACKEND_PORT/docs" -ForegroundColor White
Write-Host ""
Write-Host "📊 Job IDs:" -ForegroundColor Yellow
Write-Host "   Python:  $($pythonJob.Id)" -ForegroundColor Gray
Write-Host "   Express: $($expressJob.Id)" -ForegroundColor Gray
Write-Host ""
Write-Host "To stop services, run: Stop-Job $($pythonJob.Id),$($expressJob.Id); Remove-Job $($pythonJob.Id),$($expressJob.Id)" -ForegroundColor Yellow
Write-Host ""
Write-Host "View logs with: Receive-Job -Id <JobId> -Keep" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop monitoring (services will continue in background)" -ForegroundColor Gray
Write-Host ""

# Monitor jobs
Write-Host "📝 Monitoring services (press Ctrl+C to stop monitoring)..." -ForegroundColor Cyan
Write-Host ""

try {
    while ($true) {
        Start-Sleep -Seconds 5
        
        # Check job status
        $pythonStatus = (Get-Job -Id $pythonJob.Id).State
        $expressStatus = (Get-Job -Id $expressJob.Id).State
        
        if ($pythonStatus -eq "Failed" -or $pythonStatus -eq "Stopped") {
            Write-Host "❌ Python backend stopped unexpectedly!" -ForegroundColor Red
            Receive-Job -Id $pythonJob.Id
            break
        }
        
        if ($expressStatus -eq "Failed" -or $expressStatus -eq "Stopped") {
            Write-Host "❌ Express backend stopped unexpectedly!" -ForegroundColor Red
            Receive-Job -Id $expressJob.Id
            break
        }
    }
} finally {
    Write-Host ""
    Write-Host "Monitoring stopped. Services are still running in background." -ForegroundColor Yellow
    Write-Host "To stop: Stop-Job $($pythonJob.Id),$($expressJob.Id); Remove-Job $($pythonJob.Id),$($expressJob.Id)" -ForegroundColor Yellow
}
