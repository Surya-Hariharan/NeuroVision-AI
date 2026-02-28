"""
In-Memory Storage Implementation

Simple in-memory storage for development/testing.
Data is not persisted and will be lost when the server restarts.
"""
from typing import Optional, List
from datetime import datetime
from models import Prediction, InsertPrediction, PredictionStatistics


class MemoryStorage:
    """In-memory storage for predictions"""
    
    def __init__(self):
        self.predictions: dict[int, Prediction] = {}
        self.next_id: int = 1
    
    def create_prediction(self, prediction: InsertPrediction) -> Prediction:
        """Create a new prediction record"""
        new_prediction = Prediction(
            id=self.next_id,
            filename=prediction.filename,
            originalImageBase64=prediction.originalImageBase64,
            result=prediction.result,
            confidence=prediction.confidence,
            gradcamOverlayBase64=prediction.gradcamOverlayBase64,
            entropy=prediction.entropy,
            standardDeviation=prediction.standardDeviation,
            inferenceTimeMs=prediction.inferenceTimeMs,
            createdAt=datetime.now()
        )
        
        self.predictions[self.next_id] = new_prediction
        self.next_id += 1
        
        return new_prediction
    
    def get_predictions(self, limit: Optional[int] = None) -> List[Prediction]:
        """Get all predictions ordered by creation date (newest first)"""
        all_predictions = sorted(
            self.predictions.values(),
            key=lambda p: p.createdAt or datetime.min,
            reverse=True
        )
        
        if limit:
            return all_predictions[:limit]
        
        return all_predictions
    
    def get_prediction_by_id(self, prediction_id: int) -> Optional[Prediction]:
        """Get a single prediction by ID"""
        return self.predictions.get(prediction_id)
    
    def delete_prediction(self, prediction_id: int) -> bool:
        """Delete a prediction by ID"""
        if prediction_id in self.predictions:
            del self.predictions[prediction_id]
            return True
        return False
    
    def clear_all_predictions(self) -> int:
        """Clear all predictions"""
        count = len(self.predictions)
        self.predictions.clear()
        return count
    
    def get_statistics(self) -> PredictionStatistics:
        """Get prediction statistics"""
        all_predictions = self.get_predictions()
        
        # Count tumor types
        tumor_detected = sum(
            1 for p in all_predictions
            if any(tumor in p.result.lower() for tumor in ['glioma', 'meningioma', 'pituitary'])
        )
        no_tumor_detected = sum(
            1 for p in all_predictions
            if 'normal' in p.result.lower()
        )
        
        # Calculate averages
        total_confidence = sum(p.confidence for p in all_predictions)
        avg_confidence = total_confidence / len(all_predictions) if all_predictions else 0.0
        
        total_inference_time = sum(p.inferenceTimeMs or 0 for p in all_predictions)
        avg_inference_time = total_inference_time / len(all_predictions) if all_predictions else 0.0
        
        # Get recent predictions
        recent_predictions = all_predictions[:5]
        
        return PredictionStatistics(
            totalPredictions=len(all_predictions),
            tumorDetected=tumor_detected,
            noTumorDetected=no_tumor_detected,
            averageConfidence=avg_confidence,
            averageInferenceTime=avg_inference_time,
            recentPredictions=recent_predictions
        )


# Global storage instance
storage = MemoryStorage()
