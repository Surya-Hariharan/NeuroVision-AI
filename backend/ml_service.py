"""
ML Inference Service

Handles communication with the Python FastAPI backend for ML predictions
"""
import requests
import base64
import io
from typing import Optional, Dict, Any
from config import config


class MLInferenceService:
    """Service for communicating with ML backend"""
    
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or config.ML_BACKEND_URL
        self.timeout = config.ML_BACKEND_TIMEOUT
        self.session = requests.Session()
        
    def health_check(self, path: str = '/health') -> Dict[str, Any]:
        """Check if ML backend is healthy and model is loaded"""
        try:
            response = self.session.get(
                f"{self.base_url}{path}",
                timeout=5
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise Exception(f"ML backend health check failed: {str(e)}")
    
    def test_connection(self) -> bool:
        """Test connection to ML backend"""
        try:
            self.health_check()
            return True
        except:
            return False
    
    def predict(self, image_base64: str, enable_uncertainty: bool = False) -> Dict[str, Any]:
        """
        Send prediction request to ML backend
        
        Args:
            image_base64: Base64 encoded image (with or without data URL prefix)
            enable_uncertainty: Enable Monte Carlo dropout for uncertainty quantification
            
        Returns:
            Dictionary with prediction results
        """
        try:
            # Remove data URL prefix if present
            if ',' in image_base64:
                image_base64 = image_base64.split(',')[1]
            
            # Decode base64 to bytes
            image_bytes = base64.b64decode(image_base64)
            
            # Create BytesIO object and ensure position is at start
            image_buffer = io.BytesIO(image_bytes)
            image_buffer.seek(0)  # Reset position to beginning
            
            # Create multipart form data
            files = {
                'file': ('image.jpg', image_buffer, 'image/jpeg')
            }
            
            params = {
                'use_mc_dropout': enable_uncertainty
            }
            
            print(f"[ML Service] POST /predict/visualize (use_mc_dropout={enable_uncertainty})")
            
            response = self.session.post(
                f"{self.base_url}/predict/visualize",
                files=files,
                params=params,
                timeout=self.timeout
            )
            
            if response.status_code != 200:
                error_detail = response.text
                raise Exception(f"ML backend returned {response.status_code}: {error_detail}")
            
            result = response.json()
            print(f"[ML Service] Response 200 - Prediction: {result.get('prediction')}, Confidence: {result.get('confidence'):.2%}")
            
            return result
            
        except requests.Timeout:
            raise Exception(f"ML backend request timeout after {self.timeout}s")
        except requests.ConnectionError:
            raise Exception(f"Cannot connect to ML backend at {self.base_url}. Ensure FastAPI is running.")
        except Exception as e:
            raise Exception(f"ML prediction failed: {str(e)}")


# Global ML service instance
ml_service = MLInferenceService()
