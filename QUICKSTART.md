# 🚀 Quick Start Guide - NeuroVision AI

## Prerequisites Check
- ✅ Node.js 18+ installed
- ✅ Python 3.10+ installed
- ✅ Model trained and saved
- ✅ npm dependencies installed

---

## 🎯 One-Command Startup (Windows)

### Option 1: PowerShell Script
```powershell
.\start-services.ps1
```

### Option 2: Batch File
```cmd
start-services.bat
```

---

## 📝 Manual Startup

### Step 1: Start Python ML Backend
```bash
# From project root
python -m src.app.main
```
**Expected Output:**
```
🚀 Starting NeuroVision AI API Server
✓ Model loaded successfully!
📍 Server running at http://0.0.0.0:8000
📖 API Documentation: http://0.0.0.0:8000/docs
```

### Step 2: Start Express Backend (New Terminal)
```bash
# From project root
cd frontend
npm run dev
```
**Expected Output:**
```
🔧 Server Configuration
Environment:         development
Server:              0.0.0.0:5000
ML Backend:          http://localhost:8000
✨ Server started successfully
🌐 Frontend: http://localhost:5000
```

### Step 3: Open Application
```
http://localhost:5000
```

---

## 🔍 Testing the Setup

### 1. Check Health
```bash
# Test Express backend
curl http://localhost:5000/api/health

# Test Python backend
curl http://localhost:8000/health
```

### 2. Test Prediction
Open browser and navigate to:
```
http://localhost:5000
```
Then:
1. Click "Try Platform"
2. Upload an MRI image
3. Click "Run Analysis"
4. View results with Grad-CAM overlay

---

## 🐛 Common Issues

### Issue: "ML backend not available"
**Solution:**
1. Check if Python backend is running on port 8000
2. Verify `MODEL_PATH` environment variable
3. Check firewall settings

### Issue: "Model not found"
**Solution:**
1. Ensure model is trained: Check `results/checkpoints/notebook_training/best_model.pth`
2. Set correct path: `export MODEL_PATH=path/to/your/model.pth`
3. Retrain if necessary: Run training notebook

### Issue: "Port already in use"
**Solution:**
```powershell
# Windows: Find and kill process
netstat -ano | findstr :5000
taskkill /PID <ProcessID> /F

# Or change port in .env file
PORT=5001
```

---

## 📊 Verifying Everything Works

### Backend Checklist
- ✅ Python backend responds at http://localhost:8000/health
- ✅ Express backend responds at http://localhost:5000/api/health
- ✅ Frontend loads at http://localhost:5000
- ✅ API docs accessible at http://localhost:8000/docs

### Functional Checklist
- ✅ Can upload image
- ✅ Prediction completes successfully
- ✅ Grad-CAM overlay displays
- ✅ Confidence score shows
- ✅ Results save to history

---

## 🎓 First Time Setup

### 1. Install Dependencies
```bash
# Frontend dependencies
cd frontend
npm install

# Python dependencies
cd ..
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
# Frontend
cd frontend
cp .env.example .env
# Edit .env with your settings

# Python (optional)
export MODEL_PATH=results/checkpoints/notebook_training/best_model.pth
```

### 3. Start Services (use scripts above)

---

## 💻 Development Tips

### Watch Logs in Real-Time
```bash
# Python backend logs
# Shown in terminal where you run: python -m src.app.main

# Express backend logs
# Shown in terminal where you run: npm run dev
```

### Hot Reload
- **Frontend**: Auto-reloads on code changes (Vite)
- **Backend**: Requires manual restart
- **Python**: Requires manual restart

### API Testing
Use FastAPI interactive docs:
```
http://localhost:8000/docs
```

---

## 🛑 Stopping Services

### If using scripts:
- Close the terminal windows

### If running manually:
- Press `Ctrl+C` in each terminal

### Force kill (if needed):
```powershell
# Windows
taskkill /F /IM python.exe
taskkill /F /IM node.exe
```

---

## 📚 Next Steps

1. **Read**: [BACKEND_ARCHITECTURE.md](./BACKEND_ARCHITECTURE.md)
2. **Explore**: API documentation at http://localhost:8000/docs
3. **Test**: Try different MRI images
4. **Customize**: Modify configs in `.env`
5. **Deploy**: Follow production deployment guide

---

## 🆘 Getting Help

If you encounter issues:
1. Check logs in both terminals
2. Verify all dependencies installed
3. Ensure model file exists
4. Check network/firewall settings
5. Review [BACKEND_ARCHITECTURE.md](./BACKEND_ARCHITECTURE.md)

---

**Happy Coding! 🎉**
