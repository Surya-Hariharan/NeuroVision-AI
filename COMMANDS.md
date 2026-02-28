# 🚀 Commands to Run - NeuroVision AI Backend

## 📦 Step 1: Install New Dependency

```powershell
cd frontend
npm install
```

This installs `axios` which is required for the ML backend connector.

---

## ⚡ Step 2: Start Services

### **Option A: Automated (Recommended)**

#### Using PowerShell:
```powershell
cd ..
.\start-services.ps1
```

#### Using Batch File:
```cmd
cd ..
start-services.bat
```

### **Option B: Manual (Two Terminals)**

#### Terminal 1 - Python ML Backend:
```powershell
# From project root
python -m src.app.main
```
**Should see:**
```
🚀 Starting NeuroVision AI API Server
✓ Model loaded successfully!
📍 Server running at http://0.0.0.0:8000
```

#### Terminal 2 - Express Backend:
```powershell
# From project root
cd frontend
npm run dev
```
**Should see:**
```
🔧 Server Configuration
✨ Server started successfully
🌐 Frontend: http://localhost:5000
```

---

## ✅ Step 3: Verify It's Working

### Open in Browser:
```
http://localhost:5000
```

### Test Health Endpoints:
```powershell
# Express backend health
curl http://localhost:5000/api/health

# Python ML backend health
curl http://localhost:8000/health
```

---

## 🎯 Expected Behavior

1. **Frontend loads** at http://localhost:5000
2. **Upload an MRI image**
3. **Click "Run Analysis"**
4. **See real ML predictions** (not mocks!)
5. **View Grad-CAM++ overlay**
6. **Check confidence scores**
7. **View uncertainty metrics** (if enabled)

---

## 🐛 If Something Goes Wrong

### Python Backend Not Starting:
```powershell
# Check if model exists
Test-Path "results/checkpoints/notebook_training/best_model.pth"

# If model is elsewhere, set path:
$env:MODEL_PATH = "path/to/your/model.pth"
python -m src.app.main
```

### Port Already in Use:
```powershell
# Find what's using port 5000
netstat -ano | findstr :5000

# Kill the process (replace PID)
taskkill /PID <ProcessID> /F

# Or change port in frontend/.env
PORT=5001
```

### Frontend Won't Connect to ML Backend:
```powershell
# Check if Python backend is running
curl http://localhost:8000/health

# If not, start it:
python -m src.app.main

# Check firewall isn't blocking port 8000
```

---

## 📊 What the Logs Should Show

### Python Backend Logs:
```
🚀 Starting NeuroVision AI API Server
📦 Loading model from: results/checkpoints/notebook_training/best_model.pth
Model loaded: [...] | Device: cuda | Architecture: BaselineResNet34
✓ Model loaded successfully!
📍 Server running at http://0.0.0.0:8000
📖 API Documentation: http://0.0.0.0:8000/docs
```

### Express Backend Logs:
```
================================================================================
🔧 Server Configuration
================================================================================
Environment:         development
Server:              0.0.0.0:5000
ML Backend:          http://localhost:8000
ML Timeout:          60000ms
Database:            In-Memory (development)
Request Limit:       50mb
CORS Origin:         *
Log Level:           info
================================================================================

[server] Testing ML backend connection...
[server] ✅ ML backend connected successfully
✨ Server started successfully
🌐 Frontend: http://localhost:5000
🔌 API: http://localhost:5000/api
📊 Health Check: http://localhost:5000/api/health
🧠 ML Backend: http://localhost:8000
```

---

## 🎓 First Time Setup Checklist

- [ ] Node.js 18+ installed
- [ ] Python 3.10+ installed
- [ ] Project dependencies installed (`npm install`)
- [ ] Python packages installed (`pip install -r requirements.txt`)
- [ ] Model trained and saved
- [ ] Ports 5000 and 8000 available
- [ ] Firewall allows localhost connections

---

## 📚 Additional Resources

- **Full Architecture**: Read [BACKEND_ARCHITECTURE.md](./BACKEND_ARCHITECTURE.md)
- **Quick Start**: Read [QUICKSTART.md](./QUICKSTART.md)
- **Summary**: Read [BACKEND_IMPLEMENTATION_SUMMARY.md](./BACKEND_IMPLEMENTATION_SUMMARY.md)
- **API Docs**: Visit http://localhost:8000/docs (when Python backend is running)

---

## 🛑 Stopping Services

### If using scripts:
- **Close the terminal windows** that opened

### If running manually:
- **Press Ctrl+C** in each terminal

### Force stop all:
```powershell
# Stop all Python processes
Get-Process python | Stop-Process -Force

# Stop all Node processes
Get-Process node | Stop-Process -Force
```

---

## ✨ You're All Set!

Everything is configured and ready to use. Just run:
```powershell
cd frontend
npm install
cd ..
.\start-services.ps1
```

Then open: **http://localhost:5000**

**Happy Analyzing! 🧠🔬**
