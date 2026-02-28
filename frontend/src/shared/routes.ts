import { z } from 'zod';
import { predictions } from './schema';

export const errorSchemas = {
  validation: z.object({
    message: z.string(),
    field: z.string().optional(),
  }),
  notFound: z.object({
    message: z.string(),
  }),
  internal: z.object({
    message: z.string(),
  }),
};

export const api = {
  health: {
    method: 'GET' as const,
    path: '/api/health' as const,
    responses: {
      200: z.object({ status: z.string() }),
    },
  },
  predict: {
    method: 'POST' as const,
    path: '/api/predict/visualization' as const,
    input: z.object({
      filename: z.string(),
      imageBase64: z.string(),
      enableUncertainty: z.boolean().optional(),
    }),
    responses: {
      200: z.custom<typeof predictions.$inferSelect>(),
      400: errorSchemas.validation,
      500: errorSchemas.internal,
    },
  },
  history: {
    method: 'GET' as const,
    path: '/api/predictions' as const,
    responses: {
      200: z.array(z.custom<typeof predictions.$inferSelect>()),
    },
  }
};

export function buildUrl(path: string, params?: Record<string, string | number>): string {
  let url = path;
  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      if (url.includes(`:${key}`)) {
        url = url.replace(`:${key}`, String(value));
      }
    });
  }
  return url;
}

export type PredictInput = z.infer<typeof api.predict.input>;
export type PredictionResponse = z.infer<typeof api.predict.responses[200]>;
export type HistoryListResponse = z.infer<typeof api.history.responses[200]>;
export type ValidationError = z.infer<typeof errorSchemas.validation>;
export type InternalError = z.infer<typeof errorSchemas.internal>;
