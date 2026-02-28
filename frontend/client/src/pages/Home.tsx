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
              <span className="text-sm font-medium">Next-Generation Diagnostic AI</span>
            </div>
            
            <h1 className="text-5xl md:text-7xl font-bold mb-6 leading-tight">
              See Beyond the Scans with <br className="hidden md:block" />
              <span className="text-gradient">NeuroVision</span>
            </h1>
            
            <p className="text-lg md:text-xl text-muted-foreground mb-10 leading-relaxed max-w-2xl mx-auto">
              Harness the power of Deep Learning combined with Explainable AI (XAI) 
              to detect neurological abnormalities with unparalleled accuracy and interpretability.
            </p>
            
            <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
              <Link href="/diagnosis">
                <Button size="lg" className="w-full sm:w-auto text-base h-14 px-8 rounded-full shadow-lg shadow-primary/25 hover:shadow-xl hover:shadow-primary/30 transition-all group">
                  Try Diagnosis Platform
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
              Our platform bridges the gap between complex neural networks and clinical practice by providing transparent, quantifiable results.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
            <FeatureCard 
              icon={<Activity className="w-8 h-8 text-primary" />}
              title="Deep Learning Core"
              description="State-of-the-art CNN architectures trained on vast medical datasets for pinpoint accuracy in tumor detection."
              delay={0.1}
            />
            <FeatureCard 
              icon={<Eye className="w-8 h-8 text-accent" />}
              title="Explainable AI (Grad-CAM++)"
              description="Don't just trust the black box. Visual heatmaps show exactly which regions of the scan influenced the model's decision."
              delay={0.2}
            />
            <FeatureCard 
              icon={<Target className="w-8 h-8 text-blue-500" />}
              title="Uncertainty Quantification"
              description="Statistical models evaluate predictive entropy, letting clinicians know when the AI is highly confident or unsure."
              delay={0.3}
            />
            <FeatureCard 
              icon={<Zap className="w-8 h-8 text-amber-500" />}
              title="Real-time Inference"
              description="Optimized serving infrastructure delivers insights in milliseconds, accelerating critical workflow."
              delay={0.4}
            />
            <FeatureCard 
              icon={<ShieldCheck className="w-8 h-8 text-emerald-500" />}
              title="Secure & Private"
              description="Processing happens entirely locally or securely in the cloud without storing sensitive patient PHI."
              delay={0.5}
            />
            <FeatureCard 
              icon={<Microscope className="w-8 h-8 text-purple-500" />}
              title="Research Ready"
              description="Export comprehensive analysis reports and metadata directly into your clinical research pipelines."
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
            className="w-full h-full object-cover opacity-10 dark:opacity-20"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-background via-background/80 to-background/20" />
        </div>
        
        <div className="container relative z-10 mx-auto px-4 md:px-6 text-center max-w-3xl">
          <h2 className="text-4xl font-bold mb-6">Ready to see the future of diagnostics?</h2>
          <p className="text-xl text-muted-foreground mb-10">
            Upload a sample scan and experience the interpretability of our platform firsthand.
          </p>
          <Link href="/diagnosis">
            <Button size="lg" className="text-lg h-14 px-10 rounded-full shadow-xl shadow-primary/20">
              Start Free Analysis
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
