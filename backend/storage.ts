import { db } from "./db";
import { predictions, type InsertPrediction, type Prediction } from "@shared/schema";
import { desc, eq, sql } from "drizzle-orm";

export interface PredictionStatistics {
  totalPredictions: number;
  tumorDetected: number;
  noTumorDetected: number;
  averageConfidence: number;
  averageInferenceTime: number;
  recentPredictions: Prediction[];
}

export interface IStorage {
  // Create
  createPrediction(prediction: InsertPrediction): Promise<Prediction>;
  
  // Read
  getPredictions(limit?: number): Promise<Prediction[]>;
  getPredictionById(id: number): Promise<Prediction | undefined>;
  getStatistics(): Promise<PredictionStatistics>;
  
  // Delete
  deletePrediction(id: number): Promise<boolean>;
  clearAllPredictions(): Promise<number>;
}

export class DatabaseStorage implements IStorage {
  /**
   * Create a new prediction record
   */
  async createPrediction(prediction: InsertPrediction): Promise<Prediction> {
    const [created] = await db
      .insert(predictions)
      .values(prediction)
      .returning();
    return created;
  }

  /**
   * Get all predictions ordered by creation date (newest first)
   */
  async getPredictions(limit?: number): Promise<Prediction[]> {
    const query = db
      .select()
      .from(predictions)
      .orderBy(desc(predictions.createdAt));
    
    if (limit) {
      return await query.limit(limit);
    }
    
    return await query;
  }

  /**
   * Get a single prediction by ID
   */
  async getPredictionById(id: number): Promise<Prediction | undefined> {
    const [prediction] = await db
      .select()
      .from(predictions)
      .where(eq(predictions.id, id))
      .limit(1);
    
    return prediction;
  }

  /**
   * Delete a prediction by ID
   */
  async deletePrediction(id: number): Promise<boolean> {
    const result = await db
      .delete(predictions)
      .where(eq(predictions.id, id))
      .returning();
    
    return result.length > 0;
  }

  /**
   * Clear all predictions (useful for testing/demo reset)
   */
  async clearAllPredictions(): Promise<number> {
    const result = await db
      .delete(predictions)
      .returning();
    
    return result.length;
  }

  /**
   * Get prediction statistics
   */
  async getStatistics(): Promise<PredictionStatistics> {
    // Get all predictions for calculations
    const allPredictions = await this.getPredictions();
    
    // Calculate statistics
    const totalPredictions = allPredictions.length;
    const tumorDetected = allPredictions.filter(p => 
      p.result.toUpperCase().includes('TUMOR DETECTED')
    ).length;
    const noTumorDetected = totalPredictions - tumorDetected;
    
    // Calculate averages
    const avgConfidence = totalPredictions > 0
      ? allPredictions.reduce((sum, p) => sum + p.confidence, 0) / totalPredictions
      : 0;
    
    const avgInferenceTime = totalPredictions > 0
      ? allPredictions
          .filter(p => p.inferenceTimeMs !== null)
          .reduce((sum, p) => sum + (p.inferenceTimeMs || 0), 0) / totalPredictions
      : 0;
    
    // Get recent predictions (last 5)
    const recentPredictions = allPredictions.slice(0, 5);
    
    return {
      totalPredictions,
      tumorDetected,
      noTumorDetected,
      averageConfidence: avgConfidence,
      averageInferenceTime: avgInferenceTime,
      recentPredictions,
    };
  }
}

// Import memory storage for fallback
import { memoryStorage } from "./storage-memory";

// Use memory storage if DATABASE_URL is not set (development mode)
export const storage: IStorage = process.env.DATABASE_URL 
  ? new DatabaseStorage() 
  : memoryStorage;
