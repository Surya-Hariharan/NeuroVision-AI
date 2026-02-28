import express, { type Request, Response, NextFunction } from "express";
import { registerRoutes } from "./routes";
import { serveStatic } from "./static";
import { createServer } from "http";
import { config } from "./config";
import { 
  errorLogger, 
  errorHandler, 
  notFoundHandler,
  timeoutHandler 
} from "./middleware/error.middleware";
import { mlInferenceService } from "./services/ml-inference.service";

const app = express();
const httpServer = createServer(app);

declare module "http" {
  interface IncomingMessage {
    rawBody: unknown;
  }
}

// Print configuration on startup
config.printConfig();

// Request timeout middleware (30 seconds for most routes)
app.use(timeoutHandler(30000));

// Body parsing middleware
app.use(
  express.json({
    limit: config.get().requestSizeLimit,
    verify: (req, _res, buf) => {
      req.rawBody = buf;
    },
  }),
);

app.use(express.urlencoded({ 
  extended: false, 
  limit: config.get().requestSizeLimit 
}));

export function log(message: string, source = "express") {
  const formattedTime = new Date().toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  });

  console.log(`${formattedTime} [${source}] ${message}`);
}

// Request logging middleware
app.use((req, res, next) => {
  const start = Date.now();
  const path = req.path;
  let capturedJsonResponse: Record<string, any> | undefined = undefined;

  const originalResJson = res.json;
  res.json = function (bodyJson, ...args) {
    capturedJsonResponse = bodyJson;
    return originalResJson.apply(res, [bodyJson, ...args]);
  };

  res.on("finish", () => {
    const duration = Date.now() - start;
    if (path.startsWith("/api")) {
      let logLine = `${req.method} ${path} ${res.statusCode} in ${duration}ms`;
      if (capturedJsonResponse && config.get().logLevel === 'debug') {
        logLine += ` :: ${JSON.stringify(capturedJsonResponse)}`;
      }

      log(logLine);
    }
  });

  next();
});

(async () => {
  // Register API routes
  await registerRoutes(httpServer, app);

  // Test ML backend connection
  log("Testing ML backend connection...", "server");
  const mlConnected = await mlInferenceService.testConnection();
  if (mlConnected) {
    log("✅ ML backend connected successfully", "server");
  } else {
    log("⚠️  Warning: ML backend not available. Ensure Python FastAPI is running on " + 
        config.get().mlBackendUrl, "server");
  }

  // Error logging middleware
  app.use(errorLogger);

  // 404 handler for undefined routes
  app.use(notFoundHandler);

  // Global error handler (must be last)
  app.use(errorHandler);

  // Setup Vite for development or serve static files for production
  if (config.isProduction()) {
    serveStatic(app);
  } else {
    const { setupVite } = await import("./vite");
    await setupVite(httpServer, app);
  }

  // Start server
  const { port, host } = config.get();
  httpServer.listen(
    {
      port,
      host,
      reusePort: true,
    },
    () => {
      log(`✨ Server started successfully`, "server");
      log(`🌐 Frontend: http://localhost:${port}`, "server");
      log(`🔌 API: http://localhost:${port}/api`, "server");
      log(`📊 Health Check: http://localhost:${port}/api/health`, "server");
      log(`🧠 ML Backend: ${config.get().mlBackendUrl}`, "server");
    }
  );
})();
      log(`serving on port ${port}`);
    },
  );
})();
