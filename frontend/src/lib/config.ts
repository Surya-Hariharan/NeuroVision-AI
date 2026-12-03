/** Frontend configuration. */
export const config = {
  // The API is served from the same address: by FastAPI itself, or through the Vite proxy in development.
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || "/api",
};
