/**
 * ML Inference Service
 * 
 * Handles communication with the Python FastAPI backend for ML predictions
 */

import axios, { AxiosInstance, AxiosError } from 'axios';

export interface PredictionRequest {
  imageBase64: string;
  enableUncertainty?: boolean;
}

export interface FastAPIPredictionResponse {
  prediction: string;
  confidence: number;
  probability: number;
  gradcam_overlay: string;
  uncertainty?: {
    entropy: number;
    std: number;
    variance: number;
    rejected: boolean;
    mc_samples: number;
  };
}

export interface HealthCheckResponse {
  status: string;
  model_loaded: boolean;
  model_name: string;
  device: string;
}

export class MLInferenceService {
  private client: AxiosInstance;
  private baseUrl: string;

  constructor(baseUrl?: string) {
    this.baseUrl = baseUrl || process.env.ML_BACKEND_URL || 'http://localhost:8000';
    
    this.client = axios.create({
      baseURL: this.baseUrl,
      timeout: 60000, // 60 seconds for ML inference
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });

    // Request interceptor for logging
    this.client.interceptors.request.use(
      (config: any) => {
        console.log(`[ML Service] ${config.method?.toUpperCase()} ${config.url}`);
        return config;
      },
      (error: any) => {
        console.error('[ML Service] Request error:', error);
        return Promise.reject(error);
      }
    );

    // Response interceptor for error handling
    this.client.interceptors.response.use(
      (response: any) => {
        console.log(`[ML Service] Response ${response.status} from ${response.config.url}`);
        return response;
      },
      (error: AxiosError) => {
        if (error.response) {
          console.error(`[ML Service] Error ${error.response.status}:`, error.response.data);
        } else if (error.request) {
          console.error('[ML Service] No response received:', error.message);
        } else {
          console.error('[ML Service] Request setup error:', error.message);
        }
        return Promise.reject(this.handleError(error));
      }
    );
  }

  /**
   * Check if ML backend is healthy and model is loaded
   */
  async healthCheck(): Promise<HealthCheckResponse> {
    try {
      const response = await this.client.get<HealthCheckResponse>('/health');
      return response.data;
    } catch (error) {
      throw new Error(`ML backend health check failed: ${this.getErrorMessage(error)}`);
    }
  }

  /**
   * Send prediction request to ML backend
   */
  async predict(request: PredictionRequest): Promise<FastAPIPredictionResponse> {
    try {
      // Convert base64 to blob for multipart form data
      const base64Data = request.imageBase64.split(',')[1] || request.imageBase64;
      const binaryData = Buffer.from(base64Data, 'base64');
      
      // Create form data
      const formData = new FormData();
      const blob = new Blob([binaryData], { type: 'image/jpeg' });
      formData.append('file', blob, 'scan.jpg');
      
      if (request.enableUncertainty !== undefined) {
        formData.append('use_mc_dropout', String(request.enableUncertainty));
      }

      const startTime = Date.now();
      const response = await this.client.post<FastAPIPredictionResponse>(
        '/predict/visualize',
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        }
      );
      const inferenceTime = Date.now() - startTime;

      console.log(`[ML Service] Prediction completed in ${inferenceTime}ms`);
      
      return response.data;
    } catch (error) {
      throw new Error(`ML prediction failed: ${this.getErrorMessage(error)}`);
    }
  }

  /**
   * Get simple prediction without visualization
   */
  async predictSimple(imageBase64: string): Promise<{
    prediction: string;
    confidence: number;
    probability: number;
  }> {
    try {
      const base64Data = imageBase64.split(',')[1] || imageBase64;
      const binaryData = Buffer.from(base64Data, 'base64');
      
      const formData = new FormData();
      const blob = new Blob([binaryData], { type: 'image/jpeg' });
      formData.append('file', blob, 'scan.jpg');

      const response = await this.client.post('/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      return response.data;
    } catch (error) {
      throw new Error(`Simple prediction failed: ${this.getErrorMessage(error)}`);
    }
  }

  /**
   * Handle axios errors
   */
  private handleError(error: AxiosError): Error {
    if (error.response) {
      // Server responded with error
      const status = error.response.status;
      const data = error.response.data as any;
      
      if (status === 503) {
        return new Error('ML model not loaded. Please ensure the model file exists.');
      } else if (status === 400) {
        return new Error(`Invalid request: ${data.detail || 'Bad request'}`);
      } else if (status === 500) {
        return new Error(`ML backend error: ${data.detail || 'Internal server error'}`);
      }
      
      return new Error(`ML backend error (${status}): ${data.detail || 'Unknown error'}`);
    } else if (error.request) {
      // No response received
      return new Error(
        'Cannot connect to ML backend. Please ensure the FastAPI server is running on ' + 
        this.baseUrl
      );
    } else {
      // Request setup error
      return new Error(`Request error: ${error.message}`);
    }
  }

  /**
   * Extract error message from various error types
   */
  private getErrorMessage(error: unknown): string {
    if (error instanceof Error) {
      return error.message;
    }
    return String(error);
  }

  /**
   * Test connection to ML backend
   */
  async testConnection(): Promise<boolean> {
    try {
      const health = await this.healthCheck();
      return health.status === 'healthy' && health.model_loaded;
    } catch {
      return false;
    }
  }
}

// Singleton instance
export const mlInferenceService = new MLInferenceService();
