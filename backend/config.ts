/**
 * Environment Configuration
 * 
 * Centralized configuration management for the backend
 */

export interface Config {
  // Server Configuration
  port: number;
  host: string;
  nodeEnv: 'development' | 'production' | 'test';
  
  // Frontend Configuration
  frontendUrl: string;
  
  // ML Backend Configuration  
  mlBackendUrl: string;
  mlBackendTimeout: number;
  
  // Database Configuration
  databaseUrl?: string;
  
  // Request Limits
  requestSizeLimit: string;
  
  // CORS Configuration
  corsOrigin: string | string[];
  
  // Logging
  logLevel: 'debug' | 'info' | 'warn' | 'error';
}

class ConfigService {
  private config: Config;

  constructor() {
    this.config = this.loadConfig();
    this.validateConfig();
  }

  private loadConfig(): Config {
    return {
      // Server
      port: parseInt(process.env.PORT || '5000', 10),
      host: process.env.HOST || '0.0.0.0',
      nodeEnv: (process.env.NODE_ENV || 'development') as Config['nodeEnv'],
      
      // Frontend
      frontendUrl: process.env.FRONTEND_URL || 'http://localhost:5173',
      
      // ML Backend
      mlBackendUrl: process.env.ML_BACKEND_URL || 'http://localhost:8000',
      mlBackendTimeout: parseInt(process.env.ML_BACKEND_TIMEOUT || '60000', 10),
      
      // Database
      databaseUrl: process.env.DATABASE_URL,
      
      // Limits
      requestSizeLimit: process.env.REQUEST_SIZE_LIMIT || '50mb',
      
      // CORS
      corsOrigin: process.env.CORS_ORIGIN?.split(',') || '*',
      
      // Logging
      logLevel: (process.env.LOG_LEVEL || 'info') as Config['logLevel'],
    };
  }

  private validateConfig(): void {
    const errors: string[] = [];

    if (this.config.port < 1 || this.config.port > 65535) {
      errors.push('PORT must be between 1 and 65535');
    }

    if (!this.config.mlBackendUrl) {
      errors.push('ML_BACKEND_URL is required');
    }

    if (this.config.nodeEnv === 'production' && !this.config.databaseUrl) {
      console.warn('⚠️  Warning: DATABASE_URL not set in production environment');
    }

    if (errors.length > 0) {
      throw new Error(`Configuration validation failed:\n${errors.join('\n')}`);
    }
  }

  get(): Config {
    return { ...this.config };
  }

  isDevelopment(): boolean {
    return this.config.nodeEnv === 'development';
  }

  isProduction(): boolean {
    return this.config.nodeEnv === 'production';
  }

  isTest(): boolean {
    return this.config.nodeEnv === 'test';
  }

  printConfig(): void {
    console.log('\n' + '='.repeat(80));
    console.log('🔧 Server Configuration');
    console.log('='.repeat(80));
    console.log(`Environment:         ${this.config.nodeEnv}`);
    console.log(`Server:              ${this.config.host}:${this.config.port}`);
    console.log(`ML Backend:          ${this.config.mlBackendUrl}`);
    console.log(`ML Timeout:          ${this.config.mlBackendTimeout}ms`);
    console.log(`Database:            ${this.config.databaseUrl ? 'Configured' : 'In-Memory (development)'}`);
    console.log(`Request Limit:       ${this.config.requestSizeLimit}`);
    console.log(`CORS Origin:         ${this.config.corsOrigin}`);
    console.log(`Log Level:           ${this.config.logLevel}`);
    console.log('='.repeat(80) + '\n');
  }
}

// Singleton instance
export const config = new ConfigService();
