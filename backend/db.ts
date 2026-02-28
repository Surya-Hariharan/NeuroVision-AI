import { drizzle } from "drizzle-orm/node-postgres";
import pg from "pg";
import * as schema from "@shared/schema";

const { Pool } = pg;

// Use PostgreSQL if DATABASE_URL is set, otherwise skip database initialization
const DATABASE_URL = process.env.DATABASE_URL;

if (!DATABASE_URL) {
  console.warn("⚠️  DATABASE_URL not set. Using in-memory storage (data will not persist).");
  console.warn("⚠️  For production, set DATABASE_URL environment variable.");
}

// Only create pool if DATABASE_URL is provided
export const pool = DATABASE_URL 
  ? new Pool({ connectionString: DATABASE_URL })
  : null as any; // TypeScript hack - won't be used when DATABASE_URL is not set

export const db = pool ? drizzle(pool, { schema }) : null as any;
