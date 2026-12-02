import { useState, type FormEvent } from "react";
import { z } from "zod";
import { Layout } from "@/components/layout";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { config } from "@/lib/config";

const resultSchema = z.object({
  threshold: z.number(),
  label_area_mm2: z.number(),
  slices_scored: z.number(),
  slices_above_threshold: z.number(),
  inference_time_ms: z.number(),
  top_slices: z.array(z.object({
    slice_index: z.number(),
    score: z.number(),
    preview_png_base64: z.string(),
  })),
});

export default function FlairSliceReview() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<z.infer<typeof resultSchema> | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  async function scoreStudy(event: FormEvent) {
    event.preventDefault();
    if (!file || pending) return;
    setError("");
    setResult(null);
    setPending(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${config.flairApiBaseUrl}/api/predict/volume`, { method: "POST", body: form });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        const message = data?.detail ?? data?.message;
        if (typeof message === "string") throw new Error(message);
        if (response.status === 413) throw new Error("The upload exceeds 15 MiB.");
        throw new Error(`The FLAIR service returned HTTP ${response.status}.`);
      }
      setResult(resultSchema.parse(data));
    } catch (failure) {
      setError(failure instanceof Error && !(failure instanceof z.ZodError)
        ? failure.message
        : "The study could not be scored.");
    } finally {
      setPending(false);
    }
  }

  return (
    <Layout>
      <div className="container mx-auto max-w-6xl space-y-8 px-4 py-12 md:px-6">
        <header className="max-w-2xl space-y-3">
          <h1 className="font-display text-4xl font-bold">FLAIR slice review</h1>
          <p className="text-muted-foreground">
            Upload a de-identified, BraTS-style prepared FLAIR volume. The research model scores axial slices within a known glioma study.
          </p>
        </header>

        <Card>
          <CardHeader>
            <CardTitle>Upload FLAIR volume</CardTitle>
            <CardDescription>Use a .nii.gz file on the BraTS 240 × 240 × 155 grid, up to 15 MiB.</CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={scoreStudy} className="flex flex-wrap items-center gap-4">
              <input
                aria-label="FLAIR volume"
                accept=".nii.gz,application/gzip"
                className="max-w-full text-sm"
                disabled={pending}
                type="file"
                onChange={(event) => {
                  setFile(event.target.files?.[0] ?? null);
                  setError("");
                  setResult(null);
                }}
              />
              <Button type="submit" disabled={!file || pending}>
                {pending ? "Scoring study…" : "Score axial slices"}
              </Button>
            </form>
            {error && <p role="alert" className="mt-4 text-sm text-destructive">{error}</p>}
          </CardContent>
        </Card>

        {result && (
          <section aria-live="polite" className="space-y-4">
            <div>
              <h2 className="text-2xl font-semibold">Highest-scoring axial slices</h2>
              <p className="mt-1 text-sm text-muted-foreground">
                {result.slices_above_threshold} of {result.slices_scored} slices crossed the review threshold of {result.threshold.toFixed(3)}.
                {" "}The experimental score targets at least {result.label_area_mm2} mm² of mask coverage.
              </p>
              <p className="mt-1 text-sm text-muted-foreground">
                Server processing time {(result.inference_time_ms / 1000).toFixed(2)} s
              </p>
            </div>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
              {result.top_slices.map((slice) => (
                <Card key={slice.slice_index} className="overflow-hidden">
                  <img
                    alt={`Axial slice ${slice.slice_index + 1}`}
                    className="aspect-square w-full bg-black object-contain"
                    src={`data:image/png;base64,${slice.preview_png_base64}`}
                  />
                  <CardContent className="space-y-1 p-4">
                    <h3 className="font-semibold">Slice {slice.slice_index + 1}</h3>
                    <p className="text-sm text-muted-foreground">Model score {slice.score.toFixed(3)}</p>
                  </CardContent>
                </Card>
              ))}
            </div>
          </section>
        )}
      </div>
    </Layout>
  );
}
