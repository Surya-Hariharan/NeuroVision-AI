import { Link } from "wouter";
import { motion } from "framer-motion";
import { 
  ArrowRight, 
  Activity, 
  Eye, 
  Target, 
  Zap, 
  ShieldCheck, 
  Microscope 
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Layout } from "@/components/layout";
import { Card, CardContent } from "@/components/ui/card";

export default function Home() {
  return (
    <Layout>
      {/* Hero Section */}
      <section className="relative overflow-hidden py-24 lg:py-32">
        {/* Background Gradients */}
        <div className="absolute top-0 -left-4 w-72 h-72 bg-primary/20 rounded-full mix-blend-multiply filter blur-3xl opacity-70 animate-blob" />
        <div className="absolute top-0 -right-4 w-72 h-72 bg-accent/20 rounded-full mix-blend-multiply filter blur-3xl opacity-70 animate-blob animation-delay-2000" />
        <div className="absolute -bottom-8 left-20 w-72 h-72 bg-secondary/20 rounded-full mix-blend-multiply filter blur-3xl opacity-70 animate-blob animation-delay-4000" />

        <div className="container relative z-10 mx-auto px-4 md:px-6 text-center max-w-4xl">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
          >
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-primary/10 text-primary mb-8 border border-primary/20 shadow-sm">
              <span className="flex h-2 w-2 rounded-full bg-primary animate-pulse"></span>
              <span className="text-sm font-medium">MRI research prototype</span>
            </div>
            
            <h1 className="text-5xl md:text-7xl font-bold mb-6 leading-tight">
              See Beyond the Scans with <br className="hidden md:block" />
              <span className="text-gradient">NeuroVision</span>
            </h1>
            
            <p className="text-lg md:text-xl text-muted-foreground mb-10 leading-relaxed max-w-2xl mx-auto">
              Explore experimental MRI slice scores and Grad-CAM++ overlays with de-identified research images.
            </p>
            
            <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
              <Link href="/diagnosis">
                <Button size="lg" className="w-full sm:w-auto text-base h-14 px-8 rounded-full shadow-lg shadow-primary/25 hover:shadow-xl hover:shadow-primary/30 transition-all group">
                  Open research demo
                  <ArrowRight className="ml-2 w-5 h-5 group-hover:translate-x-1 transition-transform" />
                </Button>
              </Link>
              <Link href="#features">
                <Button size="lg" variant="outline" className="w-full sm:w-auto text-base h-14 px-8 rounded-full bg-background/50 backdrop-blur-sm">
                  Learn More
                </Button>
              </Link>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Features Grid */}
      <section id="features" className="py-24 bg-muted/30">
        <div className="container mx-auto px-4 md:px-6">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold mb-4">Why NeuroVision?</h2>
            <p className="text-muted-foreground max-w-xl mx-auto">
              Inspect the model output, dropout statistics, and activation maps for a sample image.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
            <FeatureCard 
              icon={<Activity className="w-8 h-8 text-primary" />}
              title="Deep Learning Core"
              description="A ResNet34 baseline for studying glioma-bearing FLAIR slices."
              delay={0.1}
            />
            <FeatureCard 
              icon={<Eye className="w-8 h-8 text-accent" />}
              title="Explainable AI (Grad-CAM++)"
              description="Inspect image regions associated with the model output."
              delay={0.2}
            />
            <FeatureCard 
              icon={<Target className="w-8 h-8 text-blue-500" />}
              title="Uncertainty Quantification"
              description="Inspect predictive entropy and score variation across repeated dropout passes."
              delay={0.3}
            />
            <FeatureCard 
              icon={<Zap className="w-8 h-8 text-amber-500" />}
              title="Inference Demo"
              description="Submit a research image and inspect the model response."
              delay={0.4}
            />
            <FeatureCard 
              icon={<ShieldCheck className="w-8 h-8 text-emerald-500" />}
              title="Research Uploads"
              description="Use de-identified samples. The demo retains uploads and results in memory."
              delay={0.5}
            />
            <FeatureCard 
              icon={<Microscope className="w-8 h-8 text-purple-500" />}
              title="Dataset"
              description="Development uses BraTS brain MRI volumes and glioma masks."
              delay={0.6}
            />
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-24 relative overflow-hidden">
        {/* abstract brain / medical image */}
        <div className="absolute inset-0 z-0">
          <img 
            src="https://images.unsplash.com/photo-1559757175-5700dde675bc?w=1920&h=1080&fit=crop&q=80&auto=format" 
            alt="Medical research background" 
            className="w-full h-full object-cover opacity-10"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-background via-background/80 to-background/20" />
        </div>
        
        <div className="container relative z-10 mx-auto px-4 md:px-6 text-center max-w-3xl">
          <h2 className="text-4xl font-bold mb-6">Explore the research demo</h2>
          <p className="text-xl text-muted-foreground mb-10">
            Upload a de-identified MRI sample image to inspect an experimental output.
          </p>
          <Link href="/diagnosis">
            <Button size="lg" className="text-lg h-14 px-10 rounded-full shadow-xl shadow-primary/20">
              Open research demo
            </Button>
          </Link>
        </div>
      </section>
    </Layout>
  );
}

function FeatureCard({ icon, title, description, delay }: { icon: React.ReactNode, title: string, description: string, delay: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-100px" }}
      transition={{ duration: 0.5, delay }}
    >
      <Card className="h-full bg-card/50 backdrop-blur border-border/50 shadow-lg hover:shadow-xl hover:border-primary/20 transition-all duration-300 group">
        <CardContent className="p-8">
          <div className="w-14 h-14 rounded-2xl bg-muted flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
            {icon}
          </div>
          <h3 className="text-xl font-bold mb-3">{title}</h3>
          <p className="text-muted-foreground leading-relaxed">
            {description}
          </p>
        </CardContent>
      </Card>
    </motion.div>
  );
}
