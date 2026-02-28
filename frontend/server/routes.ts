import type { Express } from "express";
import type { Server } from "http";
import { storage } from "./storage";
import { api } from "@shared/routes";
import { z } from "zod";
import { mlInferenceService } from "./services/ml-inference.service";

export async function registerRoutes(
  httpServer: Server,
  app: Express
): Promise<Server> {
  
  // Health check endpoint
  app.get(api.health.path, async (req, res) => {
    try {
      // Check both Express server and ML backend health
      const mlHealth = await mlInferenceService.healthCheck();
      res.json({ 
        status: "ok",
        express: "healthy",
        mlBackend: mlHealth.model_loaded ? "healthy" : "model not loaded",
        modelName: mlHealth.model_name,
        device: mlHealth.device
      });
    } catch (error) {
      res.status(503).json({ 
        status: "degraded",
        express: "healthy",
        mlBackend: "unavailable",
        error: error instanceof Error ? error.message : "ML backend not accessible"
      });
    }
  });

  // Prediction endpoint with ML backend integration
  app.post(api.predict.path, async (req, res) => {
    const startTime = Date.now();
    
    try {
      // Validate input
      const input = api.predict.input.parse(req.body);
      
      console.log(`[API] Processing prediction for file: ${input.filename}`);
      
      // Call ML backend for real prediction
      const mlResult = await mlInferenceService.predict({
        imageBase64: input.imageBase64,
        enableUncertainty: input.enableUncertainty ?? false,
      });

      const totalTime = Date.now() - startTime;
      
      // Store prediction in database
      const prediction = await storage.createPrediction({
        filename: input.filename,
        originalImageBase64: input.imageBase64,
        result: mlResult.prediction,
        confidence: mlResult.confidence,
        gradcamOverlayBase64: mlResult.gradcam_overlay,
        entropy: mlResult.uncertainty?.entropy ?? null,
        standardDeviation: mlResult.uncertainty?.std ?? null,
        inferenceTimeMs: totalTime,
      });

      console.log(`[API] Prediction saved with ID: ${prediction.id}, Total time: ${totalTime}ms`);
      
      res.status(200).json(prediction);
      
    } catch (err) {
      if (err instanceof z.ZodError) {
        console.error('[API] Validation error:', err.errors);
        return res.status(400).json({
          message: `Validation error: ${err.errors[0].message}`,
          field: err.errors[0].path.join('.'),
        });
      }
      
      console.error('[API] Prediction error:', err);
      const errorMessage = err instanceof Error ? err.message : 'Internal server error';
      
      res.status(500).json({ 
        message: errorMessage,
        hint: errorMessage.includes('Cannot connect') 
          ? 'Please ensure the Python FastAPI backend is running on port 8000'
          : undefined
      });
    }
  });

  // Get all predictions (history)
  app.get(api.history.path, async (req, res) => {
    try {
      const history = await storage.getPredictions();
      console.log(`[API] Retrieved ${history.length} prediction records`);
      res.json(history);
    } catch (err) {
      console.error('[API] Error fetching history:', err);
      res.status(500).json({ message: "Failed to fetch prediction history" });
    }
  });

  // Additional CRUD endpoints
  
  // Get single prediction by ID
  app.get("/api/predictions/:id", async (req, res) => {
    try {
      const id = parseInt(req.params.id);
      if (isNaN(id)) {
        return res.status(400).json({ message: "Invalid prediction ID" });
      }
      
      const prediction = await storage.getPredictionById(id);
      if (!prediction) {
        return res.status(404).json({ message: "Prediction not found" });
      }
      
      res.json(prediction);
    } catch (err) {
      console.error('[API] Error fetching prediction:', err);
      res.status(500).json({ message: "Failed to fetch prediction" });
    }
  });

  // Delete prediction by ID
  app.delete("/api/predictions/:id", async (req, res) => {
    try {
      const id = parseInt(req.params.id);
      if (isNaN(id)) {
        return res.status(400).json({ message: "Invalid prediction ID" });
      }
      
      const deleted = await storage.deletePrediction(id);
      if (!deleted) {
        return res.status(404).json({ message: "Prediction not found" });
      }
      
      console.log(`[API] Deleted prediction ID: ${id}`);
      res.json({ message: "Prediction deleted successfully", id });
    } catch (err) {
      console.error('[API] Error deleting prediction:', err);
      res.status(500).json({ message: "Failed to delete prediction" });
    }
  });

  // Clear all predictions (useful for testing)
  app.delete("/api/predictions", async (req, res) => {
    try {
      const count = await storage.clearAllPredictions();
      console.log(`[API] Cleared ${count} prediction records`);
      res.json({ message: `Cleared ${count} predictions`, count });
    } catch (err) {
      console.error('[API] Error clearing predictions:', err);
      res.status(500).json({ message: "Failed to clear predictions" });
    }
  });

  // Get prediction statistics
  app.get("/api/statistics", async (req, res) => {
    try {
      const stats = await storage.getStatistics();
      res.json(stats);
    } catch (err) {
      console.error('[API] Error fetching statistics:', err);
      res.status(500).json({ message: "Failed to fetch statistics" });
    }
  });

  return httpServer;
}
