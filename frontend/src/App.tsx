import { lazy, Suspense } from "react";
import { MotionConfig } from "framer-motion";
import { Route, Switch } from "wouter";
import LatticeLoader from "@/components/lattice-loader/LatticeLoader";
import History from "@/pages/History";
import Home from "@/pages/Home";
import Model from "@/pages/Model";
import NotFound from "@/pages/not-found";

// The viewer library is large, so the review page loads separately.
const Review = lazy(() => import("@/pages/Review"));

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <Suspense fallback={<div className="grid min-h-screen place-items-center"><LatticeLoader label="Loading the viewer" cellSize={5} gap={2} fontSize={14} color="hsl(var(--primary))" /></div>}>
        <Switch>
          <Route path="/" component={Home} />
          <Route path="/review" component={Review} />
          <Route path="/lesion-review" component={Review} />
          <Route path="/history" component={History} />
          <Route path="/model" component={Model} />
          <Route path="/about" component={Model} />
          <Route component={NotFound} />
        </Switch>
      </Suspense>
    </MotionConfig>
  );
}
