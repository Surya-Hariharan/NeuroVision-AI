import { pgTable, text, serial, real, integer, boolean, timestamp } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod";

export const predictions = pgTable("predictions", {
  id: serial("id").primaryKey(),
  filename: text("filename").notNull(),
  originalImageBase64: text("original_image_base64").notNull(),
  result: text("result").notNull(),
  confidence: real("confidence").notNull(),
  gradcamOverlayBase64: text("gradcam_overlay_base64"),
  entropy: real("entropy"),
  standardDeviation: real("standard_deviation"),
  inferenceTimeMs: integer("inference_time_ms"),
  createdAt: timestamp("created_at").defaultNow(),
});

export const insertPredictionSchema = createInsertSchema(predictions).omit({ id: true, createdAt: true });

export type Prediction = typeof predictions.$inferSelect;
export type InsertPrediction = z.infer<typeof insertPredictionSchema>;
