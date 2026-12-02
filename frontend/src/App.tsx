import { lazy, Suspense } from "react";
import { Switch, Route } from "wouter";
import { queryClient } from "./lib/queryClient";
import { QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "@/components/ui/toaster";
import { TooltipProvider } from "@/components/ui/tooltip";
import NotFound from "@/pages/not-found";

import Home from "@/pages/Home";
import FlairSliceReview from "@/pages/FlairSliceReview";

const LesionReview = lazy(() => import("@/pages/LesionReview"));

function Router() {
  return (
    <Switch>
      <Route path="/" component={Home} />
      <Route path="/diagnosis" component={FlairSliceReview} />
      <Route path="/lesion-review">
        <Suspense fallback={<p className="p-6" role="status">Loading MRI viewer…</p>}><LesionReview /></Suspense>
      </Route>
      <Route component={NotFound} />
    </Switch>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <Router />
        <Toaster />
      </TooltipProvider>
    </QueryClientProvider>
  );
}

export default App;
