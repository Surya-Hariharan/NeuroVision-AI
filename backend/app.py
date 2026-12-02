"""
Flask Backend Application for NeuroVision AI

This backend handles:
- API endpoints for the frontend
- Communication with the ML backend (FastAPI)
- In-memory storage for predictions
- CORS configuration
"""
import time
from datetime import datetime
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from pydantic import ValidationError

from config import config
from models import (
    PredictInput, InsertPrediction, HealthResponse, ErrorResponse
)
from storage import storage
from ml_service import ml_service


# Initialize Flask app
app = Flask(__name__)

# Configure CORS with explicit settings
CORS(app, 
     resources={r"/api/*": {"origins": "*"}},
     allow_headers=["Content-Type", "Authorization"],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
     supports_credentials=True)

# Configure request limits
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH


def log(message: str, source: str = "flask"):
    """Log message with timestamp"""
    timestamp = datetime.now().strftime("%I:%M:%S %p")
    print(f"{timestamp} [{source}] {message}")


# Request logging middleware
@app.before_request
def before_request():
    """Log incoming requests"""
    request.start_time = time.time()


@app.after_request
def after_request(response):
    """Log request completion"""
    if hasattr(request, 'start_time'):
        duration = int((time.time() - request.start_time) * 1000)
        if request.path.startswith('/api'):
            log(f"{request.method} {request.path} {response.status_code} in {duration}ms")
    return response


# Error handlers
@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify(ErrorResponse(message="Route not found").model_dump()), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    log(f"Internal error: {str(error)}", "error")
    return jsonify(ErrorResponse(message="Internal server error").model_dump()), 500


@app.errorhandler(ValidationError)
def validation_error(error):
    """Handle Pydantic validation errors"""
    errors = error.errors()
    first_error = errors[0] if errors else {}
    return jsonify(ErrorResponse(
        message=f"Validation error: {first_error.get('msg', 'Invalid input')}",
        field='.'.join(str(x) for x in first_error.get('loc', []))
    ).model_dump()), 400


# Routes

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        # Check ML backend health
        ml_health = ml_service.health_check(path="/health/flair")
        
        return jsonify({
            'status': 'ok',
            'express': 'healthy',
            'mlBackend': 'healthy' if ml_health.get('model_loaded') else 'model not loaded',
            'modelName': ml_health.get('model_name'),
            'device': ml_health.get('device')
        }), 200
        
    except Exception as e:
        return jsonify({
            'status': 'degraded',
            'express': 'healthy',
            'mlBackend': 'unavailable',
            'error': str(e)
        }), 503


@app.post('/api/predict/volume')
def predict_volume():
    scan = request.files.get('file')
    if scan is None or not scan.filename:
        return jsonify(message='Choose a FLAIR .nii.gz file.'), 400
    try:
        response = requests.post(
            f'{config.ML_BACKEND_URL}/predict/volume',
            files={'file': (scan.filename, scan.stream, 'application/gzip')},
            timeout=config.ML_BACKEND_TIMEOUT,
        )
        return jsonify(response.json()), response.status_code
    except requests.RequestException:
        return jsonify(message='The FLAIR inference service is unavailable.'), 503


@app.route('/api/predict/visualization', methods=['POST'])
def predict():
    """Prediction endpoint with ML backend integration"""
    start_time = time.time()
    
    try:
        # Validate input
        data = request.get_json()
        input_data = PredictInput(**data)
        
        log(f"Processing prediction for file: {input_data.filename}", "api")
        
        # Call ML backend for prediction
        ml_result = ml_service.predict(
            image_base64=input_data.imageBase64,
            enable_uncertainty=input_data.enableUncertainty or False
        )
        
        total_time = int((time.time() - start_time) * 1000)
        
        # Store prediction in database
        prediction = storage.create_prediction(InsertPrediction(
            filename=input_data.filename,
            originalImageBase64=input_data.imageBase64,
            result=ml_result['prediction'],
            confidence=ml_result['confidence'],
            gradcamOverlayBase64=ml_result.get('gradcam_overlay'),
            entropy=ml_result.get('uncertainty', {}).get('entropy') if ml_result.get('uncertainty') else None,
            standardDeviation=ml_result.get('uncertainty', {}).get('std') if ml_result.get('uncertainty') else None,
            inferenceTimeMs=total_time
        ))
        
        log(f"Prediction saved with ID: {prediction.id}, Total time: {total_time}ms", "api")
        
        return jsonify(prediction.model_dump()), 200
        
    except ValidationError as e:
        errors = e.errors()
        first_error = errors[0] if errors else {}
        log(f"Validation error: {first_error}", "api")
        return jsonify(ErrorResponse(
            message=f"Validation error: {first_error.get('msg', 'Invalid input')}",
            field='.'.join(str(x) for x in first_error.get('loc', []))
        ).model_dump()), 400
        
    except Exception as e:
        error_msg = str(e)
        log(f"Prediction error: {error_msg}", "api")
        
        hint = None
        if 'Cannot connect' in error_msg or 'Connection' in error_msg:
            hint = 'Please ensure the Python FastAPI backend is running on port 8000'
        
        return jsonify(ErrorResponse(
            message=error_msg,
            hint=hint
        ).model_dump()), 500


@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    """Get all predictions (history)"""
    try:
        history = storage.get_predictions()
        log(f"Retrieved {len(history)} prediction records", "api")
        return jsonify([p.model_dump() for p in history]), 200
    except Exception as e:
        log(f"Error fetching history: {str(e)}", "api")
        return jsonify(ErrorResponse(message="Failed to fetch prediction history").model_dump()), 500


@app.route('/api/predictions/<int:prediction_id>', methods=['GET'])
def get_prediction(prediction_id: int):
    """Get single prediction by ID"""
    try:
        prediction = storage.get_prediction_by_id(prediction_id)
        if not prediction:
            return jsonify(ErrorResponse(message="Prediction not found").model_dump()), 404
        
        return jsonify(prediction.model_dump()), 200
    except Exception as e:
        log(f"Error fetching prediction: {str(e)}", "api")
        return jsonify(ErrorResponse(message="Failed to fetch prediction").model_dump()), 500


@app.route('/api/predictions/<int:prediction_id>', methods=['DELETE'])
def delete_prediction(prediction_id: int):
    """Delete prediction by ID"""
    try:
        deleted = storage.delete_prediction(prediction_id)
        if not deleted:
            return jsonify(ErrorResponse(message="Prediction not found").model_dump()), 404
        
        log(f"Deleted prediction ID: {prediction_id}", "api")
        return jsonify({'message': 'Prediction deleted successfully', 'id': prediction_id}), 200
    except Exception as e:
        log(f"Error deleting prediction: {str(e)}", "api")
        return jsonify(ErrorResponse(message="Failed to delete prediction").model_dump()), 500


@app.route('/api/predictions', methods=['DELETE'])
def clear_predictions():
    """Clear all predictions"""
    try:
        count = storage.clear_all_predictions()
        log(f"Cleared {count} prediction records", "api")
        return jsonify({'message': f'Cleared {count} predictions', 'count': count}), 200
    except Exception as e:
        log(f"Error clearing predictions: {str(e)}", "api")
        return jsonify(ErrorResponse(message="Failed to clear predictions").model_dump()), 500


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get prediction statistics"""
    try:
        stats = storage.get_statistics()
        return jsonify(stats.model_dump()), 200
    except Exception as e:
        log(f"Error fetching statistics: {str(e)}", "api")
        return jsonify(ErrorResponse(message="Failed to fetch statistics").model_dump()), 500


def main():
    """Main entry point"""
    config.print_config()
    
    # Test ML backend connection
    log("Testing ML backend connection...", "server")
    if ml_service.test_connection():
        log("✅ ML backend connected successfully", "server")
    else:
        log(f"⚠️  Warning: ML backend not available. Ensure Python FastAPI is running on {config.ML_BACKEND_URL}", "server")
    
    # Start Flask server
    log("✨ Flask Backend API started successfully", "server")
    log(f"🔌 API: http://{config.HOST}:{config.PORT}/api", "server")
    log(f"📊 Health Check: http://{config.HOST}:{config.PORT}/api/health", "server")
    log(f"🧠 ML Backend: {config.ML_BACKEND_URL}", "server")
    
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=(config.ENV == 'development')
    )


if __name__ == '__main__':
    main()
