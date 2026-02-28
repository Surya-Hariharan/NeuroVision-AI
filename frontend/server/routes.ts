import type { Express } from "express";
import type { Server } from "http";
import { storage } from "./storage";
import { api } from "@shared/routes";
import { z } from "zod";

export async function registerRoutes(
  httpServer: Server,
  app: Express
): Promise<Server> {
  app.get(api.health.path, (req, res) => {
    res.json({ status: "ok" });
  });

  app.post(api.predict.path, async (req, res) => {
    try {
      const input = api.predict.input.parse(req.body);
      
      // MOCK PREDICTION LOGIC
      // Simulate inference time
      await new Promise((resolve) => setTimeout(resolve, 2000));
      
      // Simple mock: 50% chance of tumor for demo purposes
      const isTumor = Math.random() > 0.5;
      const confidence = 0.7 + (Math.random() * 0.28); // 70% to 98%
      
      const prediction = await storage.createPrediction({
        filename: input.filename,
        originalImageBase64: input.imageBase64,
        result: isTumor ? "TUMOR DETECTED" : "NO TUMOR DETECTED",
        confidence: confidence,
        // Mock GradCAM overlay by returning the same image for demo
        gradcamOverlayBase64: input.imageBase64,
        entropy: input.enableUncertainty ? (0.1 + Math.random() * 0.4) : null,
        standardDeviation: input.enableUncertainty ? (0.05 + Math.random() * 0.1) : null,
        inferenceTimeMs: 1500 + Math.floor(Math.random() * 1000),
      });

      res.status(200).json(prediction);
    } catch (err) {
      if (err instanceof z.ZodError) {
        return res.status(400).json({
          message: err.errors[0].message,
          field: err.errors[0].path.join('.'),
        });
      }
      console.error(err);
      res.status(500).json({ message: "Internal server error" });
    }
  });

  app.get(api.history.path, async (req, res) => {
    try {
      const history = await storage.getPredictions();
      res.json(history);
    } catch (err) {
      console.error(err);
      res.status(500).json({ message: "Internal server error" });
    }
  });

  return httpServer;
}
