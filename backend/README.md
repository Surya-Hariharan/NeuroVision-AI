# Flask Backend API

Python Flask backend for NeuroVision AI.

## Features

- RESTful API endpoints
- Communication with ML backend (FastAPI)
- In-memory prediction storage
- CORS support for frontend
- Request logging and error handling

## Installation

```bash
pip install -r requirements.txt
```

Or install from main requirements:
```bash
cd ..
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and configure:

```env
PORT=5000
HOST=0.0.0.0
FLASK_ENV=development
FRONTEND_URL=http://localhost:5173
ML_BACKEND_URL=http://localhost:8000
```

## Running

```bash
python app.py
```

The server will start on http://localhost:5000

## API Endpoints

### Health Check
- **GET** `/api/health` - Check backend and ML service health

### Predictions
- **POST** `/api/predict/visualization` - Create new prediction
- **GET** `/api/predictions` - Get all predictions
- **GET** `/api/predictions/<id>` - Get single prediction
- **DELETE** `/api/predictions/<id>` - Delete prediction
- **DELETE** `/api/predictions` - Clear all predictions

### Statistics
- **GET** `/api/statistics` - Get prediction statistics

## Project Structure

```
backend/
├── app.py           # Main Flask application
├── config.py        # Configuration management
├── models.py        # Pydantic data models
├── storage.py       # In-memory storage
├── ml_service.py    # ML backend communication
├── requirements.txt # Python dependencies
└── .env.example     # Example environment variables
```

## Development

The Flask app runs in debug mode when `FLASK_ENV=development`.

Auto-reload is enabled in development mode.
