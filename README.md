# NeuroVision AI - Brain Tumor Classification

A full-stack AI application for brain tumor classification using deep learning with uncertainty quantification.

## 🏗️ Project Structure

```
NeuroVision AI/
├── backend/          # Express.js API server
│   ├── shared/       # Shared types and schemas
│   ├── services/     # ML inference service
│   ├── middleware/   # Error handling middleware
│   └── index.ts      # Backend entry point
├── frontend/         # React + Vite frontend
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── hooks/
│   │   └── shared/   # Shared types (synced from backend)
│   └── package.json
├── src/              # Python ML backend (FastAPI)
│   ├── app/          # FastAPI application
│   ├── models/       # Model architectures
│   ├── training/     # Training pipeline
│   ├── evaluation/   # Evaluation metrics
│   └── data/         # Data processing
├── data/             # Training and test data
├── results/          # Model checkpoints
└── configs/          # Training configurations
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Node.js 18+
- npm or yarn

### Installation

1. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Backend Dependencies**
   ```bash
   cd backend
   npm install
   cd ..
   ```

3. **Install Frontend Dependencies**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

### Running the Application

#### Option 1: Use Startup Scripts (Recommended)

**Windows PowerShell:**
```powershell
.\start-dev.ps1
```

**Windows Command Prompt:**
```cmd
start-dev.bat
```

#### Option 2: Manual Start

1. **Start ML Backend (FastAPI)**
   ```powershell
   $env:KMP_DUPLICATE_LIB_OK="TRUE"
   $env:MODEL_PATH="results/checkpoints/notebook_training/best_model.pth"
   python -m src.app.main
   ```
   Runs on: http://localhost:8000

2. **Start Express Backend**
   ```powershell
   cd backend
   npm run dev
   ```
   Runs on: http://localhost:5000

3. **Start Frontend**
   ```powershell
   cd frontend
   npm run dev
   ```
   Runs on: http://localhost:5173

## 📡 API Endpoints

### Express Backend (Port 5000)
- `GET /api/health` - Health check
- `POST /api/predict/visualization` - Run prediction with Grad-CAM
- `GET /api/predictions` - Get prediction history
- `GET /api/predictions/statistics` - Get prediction analytics

### ML Backend (Port 8000)
- `GET /health` - Health check
- `POST /predict` - Raw prediction endpoint
- `POST /predict/visualization` - Prediction with Grad-CAM overlay

## 🛠️ Technology Stack

### Frontend
- **Framework:** React 18 + TypeScript
- **Build Tool:** Vite
- **UI Library:** Tailwind CSS + Radix UI
- **State Management:** TanStack Query
- **Form Handling:** React Hook Form + Zod

### Backend
- **API Server:** Express.js 5
- **Language:** TypeScript
- **Database:** PostgreSQL (with in-memory fallback)
- **ORM:** Drizzle
- **Validation:** Zod

### ML Backend
- **Framework:** FastAPI
- **ML Library:** PyTorch
- **Model:** ResNet34 with MC Dropout
- **Visualization:** Grad-CAM++
- **Image Processing:** OpenCV, PIL

## 📊 Model Information

- **Architecture:** ResNet34 with Bayesian dropout layers
- **Dataset:** BraTS2021 brain MRI scans
- **Classes:** 
  - Normal (No Tumor)
  - Glioma
  - Meningioma
  - Pituitary
- **Performance:** 98.97% AUC
- **Uncertainty Quantification:** Monte Carlo Dropout (20 samples)

## 🔧 Development

### Backend Development
```bash
cd backend
npm run dev      # Start dev server
npm run check    # Type check
npm run build    # Build for production
```

### Frontend Development
```bash
cd frontend
npm run dev      # Start dev server
npm run check    # Type check
npm run build    # Build for production
```

### ML Backend Development
```bash
# Run tests
python -m pytest tests/

# Train new model
python -m src.training.train --config configs/baseline.yaml
```

## 📝 Environment Variables

### Backend (.env)
```env
PORT=5000
HOST=0.0.0.0
NODE_ENV=development
ML_BACKEND_URL=http://localhost:8000
FRONTEND_URL=http://localhost:5173
DATABASE_URL=postgresql://user:pass@localhost:5432/neurovision
```

### Frontend (.env)
```env
VITE_API_BASE_URL=http://localhost:5000
```

### ML Backend (.env)
```env
MODEL_PATH=results/checkpoints/notebook_training/best_model.pth
KMP_DUPLICATE_LIB_OK=TRUE
```

## 🚢 Production Deployment

### Using Docker
```bash
docker-compose up -d
```

### Manual Deployment
1. Build frontend: `cd frontend && npm run build`
2. Build backend: `cd backend && npm run build`
3. Start services with production environment variables

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📞 Support

For issues and questions, please open an issue on GitHub.

