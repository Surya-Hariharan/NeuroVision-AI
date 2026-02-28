import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { Layout } from "@/components/layout";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  CardDescription,
} from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { usePredict } from "@/hooks/use-predictions";
import { type Prediction } from "@shared/schema";
import {
  UploadCloud,
  FileImage,
  X,
  Loader2,
  AlertCircle,
  CheckCircle2,
  Activity,
  BrainCircuit,
  BarChart4,
  Eye,
} from "lucide-react";

export default function Diagnosis() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [enableUncertainty, setEnableUncertainty] = useState(true);
  const [predictionResult, setPredictionResult] = useState<Prediction | null>(
    null,
  );

  const predictMutation = usePredict();

  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      const selectedFile = acceptedFiles[0];
      setFile(selectedFile);

      const objectUrl = URL.createObjectURL(selectedFile);
      setPreview(objectUrl);
      setPredictionResult(null); // Reset previous results
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "image/jpeg": [".jpg", ".jpeg"],
      "image/png": [".png"],
    },
    maxFiles: 1,
    multiple: false,
  });

  const clearFile = () => {
    setFile(null);
    setPreview(null);
    setPredictionResult(null);
  };

  const fileToBase64 = (file: File): Promise<string> => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.readAsDataURL(file);
      reader.onload = () => {
        if (typeof reader.result === "string") {
          resolve(reader.result);
        } else {
          reject(new Error("Failed to convert file to base64"));
        }
      };
      reader.onerror = (error) => reject(error);
    });
  };

  const handleAnalyze = async () => {
    if (!file) return;

    try {
      const base64String = await fileToBase64(file);
      const result = (await predictMutation.mutateAsync({
        filename: file.name,
        imageBase64: base64String,
        enableUncertainty,
      })) as Prediction;
      setPredictionResult(result);
    } catch (error) {
      // Error is handled by toast in the hook
      console.error(error);
    }
  };

  // Convert pure base64 string to a usable data URL if it doesn't have the prefix
  const getImageUrl = (
    base64Str: string | null | undefined,
    format = "image/jpeg",
  ) => {
    if (!base64Str) return "";
    if (base64Str.startsWith("data:image")) return base64Str;
    return `data:${format};base64,${base64Str}`;
  };

  return (
    <Layout>
      <div className="container mx-auto px-4 md:px-6 py-12 max-w-7xl">
        <div className="mb-10">
          <h1 className="text-3xl md:text-4xl font-bold mb-4">
            Diagnosis Engine
          </h1>
          <p className="text-muted-foreground text-lg max-w-2xl">
            Upload an MRI or CT scan image for immediate neurological analysis.
            Our models process the data securely and provide explainable
            heatmaps.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Column: Upload & Settings */}
          <div className="lg:col-span-4 space-y-6">
            <Card className="border-border/50 shadow-md">
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <UploadCloud className="w-5 h-5 text-primary" />
                  Upload Scan
                </CardTitle>
                <CardDescription>
                  Supports JPG and PNG up to 10MB.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {!file ? (
                  <div
                    {...getRootProps()}
                    className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors duration-200 ease-in-out
                      ${isDragActive ? "border-primary bg-primary/5" : "border-border hover:border-primary/50 hover:bg-muted/50"}`}
                  >
                    <input {...getInputProps()} />
                    <div className="w-12 h-12 bg-primary/10 text-primary rounded-full flex items-center justify-center mx-auto mb-4">
                      <FileImage className="w-6 h-6" />
                    </div>
                    <p className="font-medium mb-1">
                      Drag & drop your scan here
                    </p>
                    <p className="text-sm text-muted-foreground">
                      or click to browse files
                    </p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="relative rounded-xl overflow-hidden border border-border group">
                      <img
                        src={preview}
                        alt="Scan preview"
                        className="w-full h-48 object-cover object-center"
                      />
                      <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                        <Button
                          variant="destructive"
                          size="sm"
                          onClick={clearFile}
                          className="gap-2"
                        >
                          <X className="w-4 h-4" /> Remove Image
                        </Button>
                      </div>
                    </div>
                    <div className="flex items-center justify-between text-sm px-1">
                      <span className="truncate font-medium max-w-[200px]">
                        {file.name}
                      </span>
                      <span className="text-muted-foreground">
                        {(file.size / 1024 / 1024).toFixed(2)} MB
                      </span>
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="border-border/50 shadow-md">
              <CardContent className="pt-6">
                <div className="flex items-center justify-between">
                  <div className="space-y-1">
                    <Label htmlFor="uncertainty" className="font-medium">
                      Uncertainty Metrics
                    </Label>
                    <p className="text-xs text-muted-foreground">
                      Calculate entropy & std deviation
                    </p>
                  </div>
                  <Switch
                    id="uncertainty"
                    checked={enableUncertainty}
                    onCheckedChange={setEnableUncertainty}
                    disabled={predictMutation.isPending}
                  />
                </div>

                <div className="mt-8">
                  <Button
                    className="w-full h-12 text-base rounded-xl shadow-lg shadow-primary/20"
                    onClick={handleAnalyze}
                    disabled={!file || predictMutation.isPending}
                  >
                    {predictMutation.isPending ? (
                      <>
                        <Loader2 className="mr-2 w-5 h-5 animate-spin" />
                        Analyzing Scan...
                      </>
                    ) : (
                      <>
                        <Activity className="mr-2 w-5 h-5" />
                        Run Analysis
                      </>
                    )}
                  </Button>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Right Column: Results Dashboard */}
          <div className="lg:col-span-8">
            <AnimatePresence mode="wait">
              {!predictionResult && !predictMutation.isPending && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="h-full min-h-[400px] flex flex-col items-center justify-center text-center p-12 border border-dashed border-border rounded-2xl bg-muted/20"
                >
                  <BrainCircuit className="w-16 h-16 text-muted-foreground/30 mb-6" />
                  <h3 className="text-xl font-semibold mb-2">Awaiting Image</h3>
                  <p className="text-muted-foreground max-w-md">
                    Upload a scan and run the analysis to view detection
                    results, Grad-CAM overlays, and uncertainty metrics here.
                  </p>
                </motion.div>
              )}

              {predictMutation.isPending && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="h-full min-h-[400px] flex flex-col items-center justify-center p-12 border border-border rounded-2xl bg-card shadow-sm"
                >
                  <div className="w-16 h-16 border-4 border-primary/30 border-t-primary rounded-full animate-spin mb-8" />
                  <h3 className="text-xl font-semibold mb-3">
                    Processing Image through Neural Network
                  </h3>

                  <div className="w-full max-w-md space-y-2 mt-4">
                    <div className="flex justify-between text-sm text-muted-foreground">
                      <span>Feature Extraction</span>
                      <span>Processing...</span>
                    </div>
                    <Progress value={45} className="h-2" />
                  </div>
                </motion.div>
              )}

              {predictionResult && (
                <motion.div
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="grid grid-cols-1 md:grid-cols-2 gap-6"
                >
                  {/* Primary Result Card */}
                  <Card className="md:col-span-2 overflow-hidden border-border/50 shadow-lg">
                    <div
                      className={`h-2 w-full ${predictionResult.result.toUpperCase().includes("TUMOR") ? "bg-destructive" : "bg-success"}`}
                    />
                    <CardContent className="p-6 md:p-8 flex flex-col md:flex-row items-center gap-8">
                      <div className="flex-1 space-y-4 text-center md:text-left">
                        <div className="inline-flex items-center gap-2">
                          {predictionResult.result
                            .toUpperCase()
                            .includes("TUMOR") ? (
                            <AlertCircle className="w-6 h-6 text-destructive" />
                          ) : (
                            <CheckCircle2 className="w-6 h-6 text-success" />
                          )}
                          <h2 className="text-sm font-bold tracking-widest text-muted-foreground uppercase">
                            DIAGNOSIS RESULT
                          </h2>
                        </div>

                        <div className="space-y-1">
                          <h3
                            className={`text-4xl md:text-5xl font-bold ${predictionResult.result.toUpperCase().includes("TUMOR") ? "text-destructive" : "text-success"}`}
                          >
                            {predictionResult.result}
                          </h3>
                          <p className="text-xl text-muted-foreground">
                            Confidence:{" "}
                            {(predictionResult.confidence * 100).toFixed(1)}%
                          </p>
                        </div>
                      </div>

                      <div className="w-full md:w-1/3 flex justify-center">
                        <div className="relative w-32 h-32 flex items-center justify-center">
                          <svg className="w-full h-full transform -rotate-90">
                            <circle
                              cx="64"
                              cy="64"
                              r="56"
                              className="stroke-muted fill-none"
                              strokeWidth="12"
                            />
                            <circle
                              cx="64"
                              cy="64"
                              r="56"
                              className={`fill-none ${predictionResult.result.toUpperCase().includes("TUMOR") ? "stroke-destructive" : "stroke-success"} transition-all duration-1000`}
                              strokeWidth="12"
                              strokeDasharray="351.8"
                              strokeDashoffset={
                                351.8 - 351.8 * predictionResult.confidence
                              }
                              strokeLinecap="round"
                            />
                          </svg>
                          <div className="absolute flex flex-col items-center justify-center">
                            <span className="text-3xl font-bold">
                              {(predictionResult.confidence * 100).toFixed(0)}
                            </span>
                            <span className="text-xs text-muted-foreground">
                              %
                            </span>
                          </div>
                        </div>
                      </div>
                    </CardContent>
                  </Card>

                  {/* Grad-CAM Card */}
                  <Card className="border-border/50 shadow-md flex flex-col">
                    <CardHeader className="pb-3 border-b border-border/40 bg-muted/10">
                      <CardTitle className="text-lg flex items-center gap-2">
                        <Eye className="w-5 h-5 text-accent" />
                        Explainability (Grad-CAM++)
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="p-0 flex-1 relative bg-black">
                      {predictionResult.gradcamOverlayBase64 ? (
                        <div className="relative w-full h-64 md:h-full min-h-[250px] group">
                          <img
                            src={getImageUrl(
                              predictionResult.gradcamOverlayBase64,
                            )}
                            alt="GradCAM Visualization"
                            className="w-full h-full object-contain"
                          />
                          <div className="absolute inset-x-0 bottom-0 p-3 bg-gradient-to-t from-black/80 to-transparent">
                            <p className="text-xs text-white/90">
                              Heatmap indicates regions influencing the model's
                              prediction.
                            </p>
                          </div>
                        </div>
                      ) : (
                        <div className="w-full h-full min-h-[250px] flex items-center justify-center bg-muted/20 text-muted-foreground p-6 text-center">
                          <p>
                            Grad-CAM visualization not generated for this scan.
                          </p>
                        </div>
                      )}
                    </CardContent>
                  </Card>

                  {/* Metrics Cards */}
                  <div className="space-y-6 flex flex-col">
                    {enableUncertainty && (
                      <Card className="border-border/50 shadow-md">
                        <CardHeader className="pb-2">
                          <CardTitle className="text-lg flex items-center gap-2">
                            <BarChart4 className="w-5 h-5 text-blue-500" />
                            Uncertainty Analysis
                          </CardTitle>
                        </CardHeader>
                        <CardContent className="space-y-4 pt-2">
                          <div>
                            <div className="flex justify-between text-sm mb-1">
                              <span className="text-muted-foreground">
                                Predictive Entropy
                              </span>
                              <span className="font-mono font-medium">
                                {predictionResult.entropy?.toFixed(4) || "N/A"}
                              </span>
                            </div>
                            <Progress
                              value={Math.min(
                                (predictionResult.entropy || 0) * 100,
                                100,
                              )}
                              className="h-1.5"
                            />
                          </div>
                          <div>
                            <div className="flex justify-between text-sm mb-1">
                              <span className="text-muted-foreground">
                                Standard Deviation
                              </span>
                              <span className="font-mono font-medium">
                                {predictionResult.standardDeviation?.toFixed(
                                  4,
                                ) || "N/A"}
                              </span>
                            </div>
                            <Progress
                              value={Math.min(
                                (predictionResult.standardDeviation || 0) * 100,
                                100,
                              )}
                              className="h-1.5"
                            />
                          </div>
                          <div className="pt-2">
                            <Badge
                              variant={
                                (predictionResult.entropy || 0) < 0.3
                                  ? "secondary"
                                  : "destructive"
                              }
                            >
                              {(predictionResult.entropy || 0) < 0.3
                                ? "High Model Certainty"
                                : "Low Model Certainty"}
                            </Badge>
                          </div>
                        </CardContent>
                      </Card>
                    )}

                    <Card className="border-border/50 shadow-md flex-1">
                      <CardHeader className="pb-2">
                        <CardTitle className="text-lg flex items-center gap-2">
                          <Activity className="w-5 h-5 text-amber-500" />
                          Technical Metrics
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="pt-2">
                        <div className="grid grid-cols-2 gap-4">
                          <div className="bg-muted/50 p-3 rounded-lg border border-border/50">
                            <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">
                              Inference Time
                            </p>
                            <p className="text-2xl font-mono font-semibold">
                              {predictionResult.inferenceTimeMs || "---"}
                              <span className="text-sm text-muted-foreground ml-1">
                                ms
                              </span>
                            </p>
                          </div>
                          <div className="bg-muted/50 p-3 rounded-lg border border-border/50">
                            <p className="text-xs text-muted-foreground uppercase tracking-wider mb-1">
                              File Processed
                            </p>
                            <p
                              className="text-sm font-medium truncate"
                              title={predictionResult.filename}
                            >
                              {predictionResult.filename}
                            </p>
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </Layout>
  );
}
