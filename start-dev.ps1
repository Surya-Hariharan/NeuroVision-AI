# NeuroVision AI - Development Startup Script

Write-Host "🚀 Starting NeuroVision AI Services..." -ForegroundColor Cyan
Write-Host ""

# Set error action
$ErrorActionPreference = "Continue"

# Change to project directory
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

# Function to check if a port is in use
function Test-Port {
    param($Port)
    $connection = Test-NetConnection -ComputerName localhost -Port $Port -WarningAction SilentlyContinue
    return $connection.TcpTestSucceeded
}

# Kill existing processes on required ports
Write-Host "🧹 Cleaning up existing processes..." -ForegroundColor Yellow
$ports = @(5000, 5173, 8000)
foreach ($port in $ports) {
    if (Test-Port $port) {
        $process = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue | 
                   Get-Process -Id {$_.OwningProcess} -ErrorAction SilentlyContinue
        if ($process) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            Write-Host "  ✓ Stopped process on port $port" -ForegroundColor Gray
        }
    }
}
Start-Sleep -Seconds 2

# Start ML Backend (FastAPI)
Write-Host ""
Write-Host "1️⃣  Starting ML Backend (FastAPI)..." -ForegroundColor Green
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:MODEL_PATH = "results/checkpoints/notebook_training/best_model.pth"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectRoot'; `$env:KMP_DUPLICATE_LIB_OK='TRUE'; `$env:MODEL_PATH='results/checkpoints/notebook_training/best_model.pth'; python -m src.app.main" -WindowStyle Normal
Write-Host "  ✓ ML Backend starting on http://localhost:8000" -ForegroundColor Gray
Start-Sleep -Seconds 3

# Start Express Backend
Write-Host ""
Write-Host "2️⃣  Starting Express Backend..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectRoot\backend'; npm run dev" -WindowStyle Normal
Write-Host "  ✓ Express Backend starting on http://localhost:5000" -ForegroundColor Gray
Start-Sleep -Seconds 3

# Start Frontend (Vite)
Write-Host ""
Write-Host "3️⃣  Starting Frontend (Vite)..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectRoot\frontend'; npm run dev" -WindowStyle Normal
Write-Host "  ✓ Frontend starting on http://localhost:5173" -ForegroundColor Gray

Write-Host ""
Write-Host "✅ All services started!" -ForegroundColor Cyan
Write-Host ""
Write-Host "📊 Service URLs:" -ForegroundColor White
Write-Host "  🌐 Frontend:       http://localhost:5173" -ForegroundColor Cyan
Write-Host "  🔌 Express API:    http://localhost:5000/api" -ForegroundColor Cyan
Write-Host "  🧠 ML Backend:     http://localhost:8000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press any key to exit..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
