import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [
    react(),
  ],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
      "@shared": path.resolve(import.meta.dirname, "src/shared"),
    },
  },
  root: path.resolve(import.meta.dirname),
  build: {
    outDir: path.resolve(import.meta.dirname, "dist"),
    emptyOutDir: true,
  },
  server: {
    // The API runs on port 8000; the browser only ever talks to this address.
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: true } },
    fs: {
      strict: true,
      deny: ["**/.*"],
    },
  },
});
