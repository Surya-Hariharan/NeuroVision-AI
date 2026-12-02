import { Link, useLocation } from "wouter";
import { Brain, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";

export function Layout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();

  return (
    <div className="min-h-screen flex flex-col bg-background text-foreground transition-colors duration-300">
      <header className="sticky top-0 z-50 w-full border-b border-border/40 bg-glass">
        <div className="container mx-auto px-4 md:px-6 h-16 flex items-center justify-between">
          <Link href="/" className="flex items-center gap-2 group">
            <div className="bg-primary/10 p-2 rounded-xl group-hover:bg-primary/20 transition-colors">
              <Brain className="w-6 h-6 text-primary" />
            </div>
            <span className="font-display font-bold text-xl tracking-tight">
              Neuro<span className="text-primary">Vision</span> AI
            </span>
          </Link>

          <nav className="hidden md:flex items-center gap-8 font-medium text-sm text-muted-foreground">
            <Link 
              href="/" 
              className={`hover:text-primary transition-colors ${location === "/" ? "text-primary" : ""}`}
            >
              Overview
            </Link>
            <Link 
              href="/diagnosis" 
              className={`hover:text-primary transition-colors ${location === "/diagnosis" ? "text-primary" : ""}`}
            >
              FLAIR Slice Review
            </Link>
            <Link href="/lesion-review" className={location === "/lesion-review" ? "text-primary" : "hover:text-primary"}>MRI Lesion Review</Link>
          </nav>

          <div className="flex items-center gap-4">
            <Link href="/lesion-review">
              <Button className="hidden md:flex gap-2 rounded-full shadow-lg shadow-primary/25 hover:shadow-xl hover:shadow-primary/30 transition-all">
                <Sparkles className="w-4 h-4" />
                Open MRI Viewer
              </Button>
            </Link>
          </div>
        </div>
      </header>

      <main className="flex-1 w-full">
        {children}
      </main>

      <footer className="border-t border-border/40 bg-muted/30">
        <div className="container mx-auto px-4 md:px-6 py-12">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
            <div className="col-span-1 md:col-span-2">
              <div className="flex items-center gap-2 mb-4">
                <Brain className="w-6 h-6 text-primary" />
                <span className="font-display font-bold text-xl">NeuroVision AI</span>
              </div>
              <p className="text-muted-foreground leading-relaxed max-w-sm">
                A research prototype for MRI slice scoring and visualization.
              </p>
            </div>
            <div>
              <h4 className="font-display font-semibold mb-4">Platform</h4>
              <ul className="space-y-3 text-sm text-muted-foreground">
                <li><Link href="/" className="hover:text-primary transition-colors">Home</Link></li>
                <li><Link href="/diagnosis" className="hover:text-primary transition-colors">Research Demo</Link></li>
                <li><Link href="#" className="hover:text-primary transition-colors">Research</Link></li>
              </ul>
            </div>
            <div>
              <h4 className="font-display font-semibold mb-4">Legal</h4>
              <ul className="space-y-3 text-sm text-muted-foreground">
                <li><Link href="#" className="hover:text-primary transition-colors">Privacy Policy</Link></li>
                <li><Link href="#" className="hover:text-primary transition-colors">Terms of Service</Link></li>
                <li><Link href="#" className="hover:text-primary transition-colors">Medical Disclaimer</Link></li>
              </ul>
            </div>
          </div>
          <div className="mt-12 pt-8 border-t border-border/40 text-center text-sm text-muted-foreground">
            &copy; {new Date().getFullYear()} NeuroVision AI. For research and demonstrational purposes only.
          </div>
        </div>
      </footer>
    </div>
  );
}
