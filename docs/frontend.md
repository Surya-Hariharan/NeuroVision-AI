# NeuroVision AI - Frontend Documentation

## Overview

The NeuroVision AI frontend is a modern, responsive web application built with React 18, TypeScript, and Vite. The research demo accepts de-identified PNG or JPEG samples and displays experimental model output and Grad-CAM++ overlays. The intended model input is a stack of adjacent FLAIR slices. See the [dataset and orientation notes](../README.md#brats-2021-dataset-and-orientation).

---

## Table of Contents

1. [Technology Stack](#technology-stack)
2. [Project Structure](#project-structure)
3. [Setup & Installation](#setup--installation)
4. [Features](#features)
5. [Component Architecture](#component-architecture)
6. [State Management](#state-management)
7. [API Integration](#api-integration)
8. [Styling](#styling)
9. [Development](#development)
10. [Building & Deployment](#building--deployment)

---

## Technology Stack

### Core Technologies

- **React 18.3.1** - UI library with concurrent features
- **TypeScript 5.6** - Type-safe JavaScript
- **Vite 7.3.0** - Fast build tool and dev server

### UI & Styling

- **Tailwind CSS 4.0.0** - Utility-first CSS framework
- **Radix UI** - Accessible component primitives
- **Lucide React** - Icon library
- **React Dropzone** - File upload with drag-and-drop

### State & Data Management

- **TanStack Query v5** (React Query) - Server state management
- **Axios** - HTTP client
- **React Router DOM v7** - Client-side routing

### Development Tools

- **ESLint** - Linting
- **PostCSS** - CSS processing
- **TypeScript ESLint** - TypeScript-specific linting

---

## Project Structure

```
frontend/
├── public/                 # Static assets
│   └── vite.svg
├── src/
│   ├── assets/            # Images, fonts, etc.
│   ├── components/        # Reusable UI components
│   │   ├── ui/           # Base UI components (buttons, cards, etc.)
│   │   ├── layout/       # Layout components
│   │   └── shared/       # Shared components
│   ├── pages/            # Page components (routes)
│   │   ├── Home.tsx
│   │   ├── Diagnosis.tsx
│   │   ├── Results.tsx
│   │   └── About.tsx
│   ├── hooks/            # Custom React hooks
│   │   ├── usePredictions.ts
│   │   └── useAPI.ts
│   ├── services/         # API services
│   │   └── api.ts
│   ├── types/            # TypeScript type definitions
│   │   └── index.ts
│   ├── utils/            # Utility functions
│   │   └── helpers.ts
│   ├── App.tsx           # Root component
│   ├── main.tsx          # Entry point
│   └── index.css         # Global styles
├── index.html            # HTML template
├── package.json          # Dependencies
├── tsconfig.json         # TypeScript config
├── vite.config.ts        # Vite config
├── tailwind.config.js    # Tailwind config
└── postcss.config.js     # PostCSS config
```

---

## Setup & Installation

### Prerequisites

- Node.js 18+ and npm/yarn/pnpm
- Git

### Installation Steps

#### 1. Navigate to Frontend Directory

```bash
cd frontend
```

#### 2. Install Dependencies

```bash
# Using npm
npm install

# Using yarn
yarn install

# Using pnpm
pnpm install
```

#### 3. Configure Environment

Create `.env` file in `frontend/` directory:

```env
VITE_API_BASE_URL=http://localhost:5000/api
VITE_APP_NAME=NeuroVision AI
VITE_APP_VERSION=1.0.0
```

#### 4. Start Development Server

```bash
npm run dev
```

The application will be available at `http://localhost:5173`

---

## Features

### 1. Home Page

**Purpose:** Landing page with project overview

**Features:**
- Hero section with call-to-action
- Features showcase
- Technology highlights
- Quick navigation

**Components:**
- `Hero` - Main landing section
- `FeatureCard` - Individual feature display
- `TechnologyStack` - Tech stack showcase

### 2. Diagnosis Page

**Purpose:** Upload and analyze brain scans

**Features:**
- Drag-and-drop file upload
- File type validation (PNG, JPG)
- File size validation (max 10MB)
- Preview uploaded images
- Enable/disable uncertainty metrics
- Real-time analysis
- Results display with:
  - Prediction label (Tumor/No Tumor)
  - Probability score
  - Confidence level
  - Grad-CAM++ heatmap overlay
  - Uncertainty metrics (if enabled)

**Key Components:**
```typescript
// File upload with dropzone
const { getRootProps, getInputProps, isDragActive } = useDropzone({
  accept: {
    'image/jpeg': ['.jpg', '.jpeg'],
    'image/png': ['.png']
  },
  maxSize: 10 * 1024 * 1024, // 10MB
  onDrop: handleFileDrop
});
```

### 3. Results Page

**Purpose:** View prediction history

**Features:**
- List all past predictions
- Filter by result type
- Sort by date/probability
- View detailed results
- Delete predictions

### 4. About Page

**Purpose:** Project information

**Features:**
- Technology overview
- Model architecture details
- Usage instructions
- FAQ section

---

## Component Architecture

### Base UI Components (`components/ui/`)

#### Button Component

```typescript
// components/ui/button.tsx
import { cn } from '@/utils/helpers';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'default' | 'primary' | 'secondary' | 'destructive';
  size?: 'sm' | 'md' | 'lg';
}

export function Button({ 
  variant = 'default', 
  size = 'md', 
  className, 
  children,
  ...props 
}: ButtonProps) {
  return (
    <button
      className={cn(
        'rounded-lg font-medium transition-colors',
        {
          'bg-primary text-white hover:bg-primary/90': variant === 'primary',
          'bg-secondary text-secondary-foreground': variant === 'secondary',
          'bg-destructive text-destructive-foreground': variant === 'destructive',
          'px-3 py-1.5 text-sm': size === 'sm',
          'px-4 py-2 text-base': size === 'md',
          'px-6 py-3 text-lg': size === 'lg',
        },
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}
```

#### Card Component

```typescript
// components/ui/card.tsx
export function Card({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        'rounded-xl border bg-card text-card-foreground shadow-sm',
        className
      )}
      {...props}
    >
      {children}
    </div>
  );
}

export function CardHeader({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('flex flex-col space-y-1.5 p-6', className)} {...props} />;
}

export function CardTitle({ className, ...props }: React.HTMLAttributes<HTMLHeadingElement>) {
  return <h3 className={cn('text-2xl font-semibold leading-none tracking-tight', className)} {...props} />;
}

export function CardContent({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('p-6 pt-0', className)} {...props} />;
}
```

### Layout Components (`components/layout/`)

#### Navigation

```typescript
// components/layout/Navbar.tsx
import { Link } from 'react-router-dom';

export function Navbar() {
  return (
    <nav className="border-b bg-background">
      <div className="container mx-auto px-4 py-4 flex items-center justify-between">
        <Link to="/" className="text-2xl font-bold text-primary">
          NeuroVision AI
        </Link>
        
        <div className="flex gap-6">
          <Link to="/" className="hover:text-primary transition-colors">
            Home
          </Link>
          <Link to="/diagnosis" className="hover:text-primary transition-colors">
            Diagnosis
          </Link>
          <Link to="/results" className="hover:text-primary transition-colors">
            Results
          </Link>
          <Link to="/about" className="hover:text-primary transition-colors">
            About
          </Link>
        </div>
      </div>
    </nav>
  );
}
```

#### Layout Wrapper

```typescript
// components/layout/Layout.tsx
import { Navbar } from './Navbar';
import { Footer } from './Footer';

interface LayoutProps {
  children: React.ReactNode;
}

export function Layout({ children }: LayoutProps) {
  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1">
        {children}
      </main>
      <Footer />
    </div>
  );
}
```

---

## State Management

### TanStack Query (React Query)

**Purpose:** Server state management and caching

#### Query Setup

```typescript
// src/main.tsx
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 1000 * 60 * 5, // 5 minutes
      retry: 3,
      refetchOnWindowFocus: false,
    },
  },
});

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </React.StrictMode>
);
```

#### Custom Hooks

```typescript
// hooks/usePredictions.ts
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { api } from '@/services/api';

export function usePredictions() {
  return useQuery({
    queryKey: ['predictions'],
    queryFn: api.getPredictions,
  });
}

export function usePredictionMutation() {
  const queryClient = useQueryClient();
  
  return useMutation({
    mutationFn: api.predictWithVisualization,
    onSuccess: (data) => {
      // Invalidate and refetch predictions
      queryClient.invalidateQueries({ queryKey: ['predictions'] });
      
      // Show success toast
      toast.success('Analysis complete!');
    },
    onError: (error) => {
      toast.error('Analysis failed. Please try again.');
      console.error('Prediction error:', error);
    },
  });
}
```

### Local State

**Using useState for component-level state:**

```typescript
const [file, setFile] = useState<File | null>(null);
const [preview, setPreview] = useState<string | null>(null);
const [enableUncertainty, setEnableUncertainty] = useState(false);
const [predictionResult, setPredictionResult] = useState<Prediction | null>(null);
```

---

## API Integration

### API Service

```typescript
// services/api.ts
import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000/api';

const apiClient = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor
apiClient.interceptors.request.use(
  (config) => {
    console.log('Request:', config.method?.toUpperCase(), config.url);
    return config;
  },
  (error) => {
    return Promise.reject(error);
  }
);

// Response interceptor
apiClient.interceptors.response.use(
  (response) => {
    console.log('Response:', response.status, response.config.url);
    return response;
  },
  (error) => {
    console.error('API Error:', error.response?.status, error.message);
    return Promise.reject(error);
  }
);

export const api = {
  // Health check
  healthCheck: async () => {
    const response = await apiClient.get('/health');
    return response.data;
  },

  // Predictions
  predictWithVisualization: async (data: PredictInput) => {
    const response = await apiClient.post('/predict/visualization', data);
    return response.data;
  },

  getPrediction: async (id: string) => {
    const response = await apiClient.get(`/predict/${id}`);
    return response.data;
  },

  getPredictions: async () => {
    const response = await apiClient.get('/predictions');
    return response.data;
  },

  // Statistics
  getStatistics: async () => {
    const response = await apiClient.get('/statistics');
    return response.data;
  },
};
```

### Type Definitions

```typescript
// types/index.ts
export interface PredictInput {
  filename: string;
  imageBase64: string;
  enableUncertainty: boolean;
}

export interface Prediction {
  id: string;
  filename: string;
  prediction: 0 | 1;
  probability: number;
  label: string;
  confidence: 'LOW' | 'MEDIUM' | 'HIGH';
  gradcam_image?: string;
  original_image?: string;
  uncertainty?: {
    entropy: number;
    std_deviation: number;
  };
  timestamp: string;
}

export interface Statistics {
  total_predictions: number;
  positive_predictions: number;
  negative_predictions: number;
  average_probability: number;
  positive_rate: number;
}
```

---

## Styling

### Tailwind CSS Configuration

```javascript
// tailwind.config.js
/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          DEFAULT: '#3b82f6',
          foreground: '#ffffff',
        },
        secondary: {
          DEFAULT: '#64748b',
          foreground: '#ffffff',
        },
        destructive: {
          DEFAULT: '#ef4444',
          foreground: '#ffffff',
        },
        muted: {
          DEFAULT: '#f1f5f9',
          foreground: '#64748b',
        },
        accent: {
          DEFAULT: '#f1f5f9',
          foreground: '#0f172a',
        },
        border: '#e2e8f0',
        background: '#ffffff',
        foreground: '#0f172a',
        card: {
          DEFAULT: '#ffffff',
          foreground: '#0f172a',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      animation: {
        'spin-slow': 'spin 3s linear infinite',
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
}
```

### Global Styles

```css
/* src/index.css */
@import 'tailwindcss';

@layer base {
  * {
    @apply border-border;
  }
  
  body {
    @apply bg-background text-foreground;
    font-feature-settings: "rlig" 1, "calt" 1;
  }
}

@layer utilities {
  .text-balance {
    text-wrap: balance;
  }
}
```

### Component-Specific Styles

```tsx
// Inline Tailwind classes
<div className="flex items-center justify-between p-4 bg-card rounded-lg shadow-md hover:shadow-lg transition-shadow duration-200">
  <h2 className="text-xl font-bold text-foreground">
    Prediction Result
  </h2>
  
  <Badge className={cn(
    "text-sm font-medium px-3 py-1",
    prediction === 1 
      ? "bg-red-100 text-red-700" 
      : "bg-green-100 text-green-700"
  )}>
    {prediction === 1 ? "Tumor Present" : "No Tumor"}
  </Badge>
</div>
```

---

## Development

### Running Development Server

```bash
npm run dev
```

Server starts at `http://localhost:5173`

### Building for Production

```bash
npm run build
```

Output in `dist/` directory

### Preview Production Build

```bash
npm run preview
```

### Linting

```bash
# Run ESLint
npm run lint

# Auto-fix issues
npm run lint:fix
```

### Type Checking

```bash
# Run TypeScript compiler
npm run type-check

# Watch mode
npm run type-check:watch
```

---

## Building & Deployment

### Production Build

```bash
npm run build
```

**Output:**
- `dist/` - Production-ready files
- Minified JavaScript
- Optimized CSS
- Compressed assets

### Environment Variables

**Production `.env.production`:**

```env
VITE_API_BASE_URL=https://api.neurovision-ai.com/api
VITE_APP_NAME=NeuroVision AI
VITE_APP_VERSION=1.0.0
VITE_ENABLE_ANALYTICS=true
```

### Docker Deployment

**Dockerfile:**

```dockerfile
# Build stage
FROM node:18-alpine as build

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

# Production stage
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
```

**nginx.conf:**

```nginx
server {
  listen 80;
  server_name localhost;
  root /usr/share/nginx/html;
  index index.html;

  location / {
    try_files $uri $uri/ /index.html;
  }

  location /api {
    proxy_pass http://backend:5000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection 'upgrade';
    proxy_set_header Host $host;
    proxy_cache_bypass $http_upgrade;
  }
}
```

**Build and Run:**

```bash
# Build image
docker build -t neurovision-frontend .

# Run container
docker run -p 80:80 neurovision-frontend
```

### Static Hosting (Vercel, Netlify, etc.)

**Vercel:**

```bash
npm install -g vercel
vercel deploy
```

**Netlify:**

```bash
npm install -g netlify-cli
netlify deploy --prod
```

---

## Performance Optimization

### Code Splitting

```typescript
// Lazy load routes
import { lazy, Suspense } from 'react';

const Diagnosis = lazy(() => import('./pages/Diagnosis'));
const Results = lazy(() => import('./pages/Results'));

function App() {
  return (
    <Suspense fallback={<Loading />}>
      <Routes>
        <Route path="/diagnosis" element={<Diagnosis />} />
        <Route path="/results" element={<Results />} />
      </Routes>
    </Suspense>
  );
}
```

### Image Optimization

```typescript
// Compress images before upload
async function compressImage(file: File): Promise<File> {
  const options = {
    maxSizeMB: 1,
    maxWidthOrHeight: 1920,
    useWebWorker: true,
  };
  
  return await imageCompression(file, options);
}
```

### Caching Strategies

```typescript
// Service Worker for offline support
// public/sw.js
self.addEventListener('fetch', (event) => {
  event.respondWith(
    caches.match(event.request).then((response) => {
      return response || fetch(event.request);
    })
  );
});
```

---

## Best Practices

### TypeScript

- Always define interfaces for props
- Use strict mode
- Avoid `any` type
- Leverage type inference

### React

- Use functional components
- Implement proper error boundaries
- Optimize re-renders with `memo` and `useCallback`
- Follow component composition patterns

### State Management

- Use React Query for server state
- Keep local state close to where it's used
- Avoid prop drilling with context

### Accessibility

- Use semantic HTML
- Provide ARIA labels
- Ensure keyboard navigation
- Test with screen readers

---

## Troubleshooting

### Common Issues

#### 1. Module Not Found

**Problem:** Import errors

**Solution:** Check `tsconfig.json` path aliases:

```json
{
  "compilerOptions": {
    "paths": {
      "@/*": ["./src/*"]
    }
  }
}
```

#### 2. CORS Errors

**Problem:** API requests blocked

**Solution:** Ensure backend CORS is configured for frontend origin

#### 3. Build Fails

**Problem:** TypeScript errors prevent build

**Solution:** Run type check and fix errors:

```bash
npm run type-check
```

---

## Contributing

### Code Style Guide

- Use 2 spaces for indentation
- Use single quotes for strings
- Add trailing commas
- Use meaningful variable names
- Write JSDoc comments for complex functions

### Component Template

```typescript
/**
 * ComponentName - Brief description
 * 
 * @param {ComponentNameProps} props - Component props
 * @returns {JSX.Element} Rendered component
 */
interface ComponentNameProps {
  // Props definition
}

export function ComponentName({ prop1, prop2 }: ComponentNameProps) {
  // Component logic
  
  return (
    // JSX
  );
}
```

---

## Resources

- [React Documentation](https://react.dev)
- [TypeScript Handbook](https://www.typescriptlang.org/docs/)
- [Tailwind CSS](https://tailwindcss.com/docs)
- [TanStack Query](https://tanstack.com/query/latest)
- [Vite Guide](https://vitejs.dev/guide/)

---

**Last Updated:** February 28, 2026  
**Version:** 1.0.0
