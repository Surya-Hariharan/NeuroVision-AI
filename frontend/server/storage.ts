import { db } from "./db";
import { predictions, type InsertPrediction, type Prediction } from "@shared/schema";
import { desc } from "drizzle-orm";

export interface IStorage {
  createPrediction(prediction: InsertPrediction): Promise<Prediction>;
  getPredictions(): Promise<Prediction[]>;
}

export class DatabaseStorage implements IStorage {
  async createPrediction(prediction: InsertPrediction): Promise<Prediction> {
    const [created] = await db.insert(predictions).values(prediction).returning();
    return created;
  }

  async getPredictions(): Promise<Prediction[]> {
    return await db.select().from(predictions).orderBy(desc(predictions.createdAt));
  }
}

export const storage = new DatabaseStorage();
