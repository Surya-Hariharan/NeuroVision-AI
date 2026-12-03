/** Frontend configuration. */
export const config = {
  // FastAPI server that runs the lesion model.
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
};
