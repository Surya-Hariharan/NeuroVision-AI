/**
 * In-Memory Storage Implementation
 * 
 * Simple in-memory storage for development/testing when PostgreSQL is not available.
 * Data is not persisted and will be lost when the server restarts.
 */

import type { InsertPrediction, Prediction } from "@shared/schema";
import type { IStorage, PredictionStatistics } from "./storage";

export class MemoryStorage implements IStorage {
  private predictions: Map<number, Prediction> = new Map();
  private nextId: number = 1;

  /**
   * Create a new prediction record
   */
  async createPrediction(prediction: InsertPrediction): Promise<Prediction> {
    const newPrediction: Prediction = {
      ...prediction,
      id: this.nextId++,
      gradcamOverlayBase64: prediction.gradcamOverlayBase64 ?? null,
      entropy: prediction.entropy ?? null,
      standardDeviation: prediction.standardDeviation ?? null,
      inferenceTimeMs: prediction.inferenceTimeMs ?? null,
      createdAt: new Date(),
    };
    
    this.predictions.set(newPrediction.id, newPrediction);
    return newPrediction;
  }

  /**
   * Get all predictions ordered by creation date (newest first)
   */
  async getPredictions(limit?: number): Promise<Prediction[]> {
    const allPredictions = Array.from(this.predictions.values())
      .sort((a, b) => (b.createdAt?.getTime() ?? 0) - (a.createdAt?.getTime() ?? 0));
    
    if (limit) {
      return allPredictions.slice(0, limit);
    }
    
    return allPredictions;
  }

  /**
   * Get a single prediction by ID
   */
  async getPredictionById(id: number): Promise<Prediction | undefined> {
    return this.predictions.get(id);
  }

  /**
   * Delete a prediction by ID
   */
  async deletePrediction(id: number): Promise<boolean> {
    return this.predictions.delete(id);
  }

  /**
   * Clear all predictions
   */
  async clearAllPredictions(): Promise<number> {
    const count = this.predictions.size;
    this.predictions.clear();
    return count;
  }

  /**
   * Get prediction statistics
   */
  async getStatistics(): Promise<PredictionStatistics> {
    const allPredictions = await this.getPredictions();
    
    const tumorDetected = allPredictions.filter(p => p.result.toLowerCase().includes("glioma") || p.result.toLowerCase().includes("meningioma") || p.result.toLowerCase().includes("pituitary")).length;
    const noTumorDetected = allPredictions.filter(p => p.result.toLowerCase().includes("normal")).length;
    
    const totalConfidence = allPredictions.reduce((sum, p) => sum + p.confidence, 0);
    const averageConfidence = allPredictions.length > 0 
      ? totalConfidence / allPredictions.length 
      : 0;
    
    const totalInferenceTime = allPredictions.reduce((sum, p) => {
      return sum + (p.inferenceTimeMs || 0);
    }, 0);
    const averageInferenceTime = allPredictions.length > 0
      ? totalInferenceTime / allPredictions.length
      : 0;
    
    const recentPredictions = allPredictions.slice(0, 5);
    
    return {
      totalPredictions: allPredictions.length,
      tumorDetected,
      noTumorDetected,
      averageConfidence,
      averageInferenceTime,
      recentPredictions,
    };
  }
}

// Export singleton instance
export const memoryStorage = new MemoryStorage();
