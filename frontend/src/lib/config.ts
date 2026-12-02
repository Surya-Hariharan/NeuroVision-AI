/**
 * Frontend Configuration
 */

const getApiBaseUrl = (): string => {
  // Use environment variable if available, otherwise default to localhost:5000
  return import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000';
};

export const config = {
  apiBaseUrl: getApiBaseUrl(),
  flairApiBaseUrl: import.meta.env.VITE_FLAIR_API_BASE_URL || import.meta.env.VITE_API_BASE_URL || "http://localhost:8000",

  // API endpoints
  api: {
    predict: `${getApiBaseUrl()}/api/predict`,
    history: `${getApiBaseUrl()}/api/predictions/history`,
    statistics: `${getApiBaseUrl()}/api/predictions/statistics`,
    health: `${getApiBaseUrl()}/api/health`,
  }
};
