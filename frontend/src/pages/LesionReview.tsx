import { useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import { Niivue, NVImage, SLICE_TYPE } from "@niivue/niivue";
import { Layout } from "@/components/layout";
import { Button } from "@/components/ui/button";
import { config } from "@/lib/config";

const transparentBelowMinimum = 1;
const sequences = { flair: "FLAIR", t1: "T1", t1ce: "T1 post-contrast", t2: "T2" } as const;
type Sequence = keyof typeof sequences;
const sequenceKeys = Object.keys(sequences) as Sequence[];
const regions = {
  whole_tumor: "Whole tumor region",
  tumor_core: "Tumor core",
  enhancing_tumor: "Enhancing tumor",
} as const;
type Measurement = {
  volume_ml: number;
  extent_mm: { left_right: number; anterior_posterior: number; inferior_superior: number } | null;
};
type InputCheck = { check: string; status: "ok" | "warning"; detail: string };
type Result = {
  epoch: number;
  recipe: string | null;
  planes: string[];
  input_checks: InputCheck[];
  plane_disagreement: number | null;
  measurements: Record<keyof typeof regions, Measurement>;
  mask_nifti_gzip_base64: string;
  gradcam_nifti_gzip_base64: string | null;
  gradcam_axial_index: number | null;
  held_out_evaluation_available: boolean;
};
type Layer = "mri" | "mask" | "heatmap";

function overlayFile(content: string, name: string) {
  const binary = atob(content);
  return new File([Uint8Array.from(binary, (character) => character.charCodeAt(0))], name);
}

function VolumeViewer({ scan, result, layer }: { scan: File; result: Result | null; layer: Layer }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [view, setView] = useState<Niivue | null>(null);
  const [error, setError] = useState("");
  const overlays = useMemo(() => result && ({
    mask: overlayFile(result.mask_nifti_gzip_base64, "segmentation.nii.gz"),
    heatmap: result.gradcam_nifti_gzip_base64 && overlayFile(result.gradcam_nifti_gzip_base64, "gradcam.nii.gz"),
  }), [result]);

  useEffect(() => {
    const viewer = new Niivue({ dragAndDropEnabled: false, isColorbar: false });
    const element = canvas.current!;
    let active = true;
    let attached = false;
    async function open() {
      const background = await NVImage.loadFromFile({ file: scan });
      const mask = overlays && await NVImage.loadFromFile({ file: overlays.mask, opacity: 0 });
      if (mask) mask.setColormapLabel({
        I: [0, 1, 2, 3, 4],
        R: [0, 49, 95, 0, 239], G: [0, 202, 151, 0, 177], B: [0, 202, 255, 0, 61],
        A: [0, 255, 255, 0, 255],
      });
      const heatmap = overlays?.heatmap && await NVImage.loadFromFile({
        file: overlays.heatmap, colormap: "hot", opacity: 0, cal_min: 1, cal_max: 255,
      });
      if (heatmap) heatmap.colormapType = transparentBelowMinimum;
      if (!active) return;
      await viewer.attachToCanvas(element);
      attached = true;
      if (!active) { viewer.cleanup(); return; }
      viewer.addVolume(background);
      if (mask) viewer.addVolume(mask);
      if (heatmap) viewer.addVolume(heatmap);
      viewer.setSliceType(SLICE_TYPE.MULTIPLANAR);
      setView(viewer);
    }
    void open().catch((cause: unknown) => {
      if (active) setError(cause instanceof Error ? cause.message : "Could not open MRI.");
    });
    return () => {
      active = false;
      if (attached) viewer.cleanup();
    };
  }, [scan, overlays]);

  useEffect(() => {
    if (!view) return;
    if (view.volumes.length > 1) view.setOpacity(1, layer === "mask" ? 0.45 : 0);
    if (view.volumes.length > 2) view.setOpacity(2, layer === "heatmap" ? 0.6 : 0);
    if (layer === "heatmap" && result?.gradcam_axial_index != null) {
      view.scene.crosshairPos[2] = (result.gradcam_axial_index + 0.5) / 155;
      view.drawScene();
    }
  }, [view, layer, result]);

  return (
    <>
      {error && <p role="alert" className="p-4 text-destructive">{error}</p>}
      <div className="h-[min(68vh,680px)] min-h-[280px] bg-black">
        <canvas ref={canvas} aria-label="MRI viewer with axial, coronal and sagittal views" />
      </div>
    </>
  );
}

export default function LesionReview() {
  const [files, setFiles] = useState<Partial<Record<Sequence, File>>>({});
  const [sequence, setSequence] = useState<Sequence>("flair");
  const [result, setResult] = useState<Result | null>(null);
  const [layer, setLayer] = useState<Layer>("mri");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [viewerVersion, setViewerVersion] = useState(0);
  const scan = files[sequence] ?? sequenceKeys.map((key) => files[key]).find(Boolean);

  async function analyze(event: FormEvent) {
    event.preventDefault();
    const form = new FormData();
    for (const key of sequenceKeys) {
      const file = files[key];
      if (!file) return;
      form.append(key, file);
    }
    setBusy(true);
    setResult(null);
    setLayer("mri");
    setError("");
    try {
      const response = await fetch(`${config.apiBaseUrl}/lesion/analyze`, { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "MRI analysis failed.");
      setResult(data as Result);
      setLayer("mask");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not reach the MRI backend.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Layout>
      <section className="container mx-auto space-y-6 px-4 py-10 md:px-6">
        <div className="space-y-2">
          <h1 className="font-display text-3xl font-bold">MRI lesion review</h1>
          <p className="text-muted-foreground">Research use only. Upload four de-identified, co-registered BraTS-style NIfTI volumes from the same study.</p>
        </div>
        <form onSubmit={analyze} className="space-y-4 rounded-xl border p-4">
          <fieldset disabled={busy} className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {sequenceKeys.map((key) => (
              <label key={key} className="min-w-0 space-y-1 text-sm font-medium">
                <span>{sequences[key]}</span>
                <input type="file" accept=".nii,.gz" className="block w-full text-sm" onChange={(event) => {
                  setFiles({ ...files, [key]: event.currentTarget.files?.[0] });
                  setViewerVersion((value) => value + 1);
                  setResult(null);
                  setLayer("mri");
                  setError("");
                }} />
              </label>
            ))}
          </fieldset>
          <Button type="submit" disabled={busy || !sequenceKeys.every((key) => files[key])}>
            {busy ? "Analyzing study…" : "Analyze study"}
          </Button>
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        </form>
        {scan && (
          <section className="overflow-hidden rounded-xl border">
            <div className="flex flex-wrap items-center gap-3 p-3">
              <label className="flex items-center gap-2 text-sm">
                MRI sequence
                <select value={sequenceKeys.find((key) => files[key] === scan)} onChange={(event) => setSequence(event.target.value as Sequence)} className="rounded border bg-background p-2">
                  {sequenceKeys.filter((key) => files[key]).map((key) => <option key={key} value={key}>{sequences[key]}</option>)}
                </select>
              </label>
              <div className="flex flex-wrap gap-2">
                <Button size="sm" type="button" variant={layer === "mri" ? "default" : "outline"} onClick={() => setLayer("mri")}>MRI only</Button>
                <Button size="sm" type="button" variant={layer === "mask" ? "default" : "outline"} disabled={!result} onClick={() => setLayer("mask")}>Segmentation</Button>
                <Button size="sm" type="button" variant={layer === "heatmap" ? "default" : "outline"} disabled={!result?.gradcam_nifti_gzip_base64} onClick={() => setLayer("heatmap")}>Grad-CAM++</Button>
              </div>
            </div>
            <VolumeViewer key={`${viewerVersion}-${sequence}-${!!result}`} scan={scan} result={result} layer={layer} />
            {layer === "mask" && <p className="p-3 text-sm">Cyan · Nonenhancing core &nbsp; Blue · Edema &nbsp; Gold · Enhancing tumor</p>}
            {layer === "heatmap" && <p className="p-3 text-sm">Grad-CAM++ explains the whole-tumor score on axial slice {(result?.gradcam_axial_index ?? 0) + 1}, where the predicted region is largest.</p>}
          </section>
        )}
        {result && result.input_checks.length > 0 && (
          <section className="space-y-2 rounded-xl border p-4" aria-labelledby="input-checks">
            <h2 id="input-checks" className="text-lg font-semibold">Input checks</h2>
            <p className="text-sm text-muted-foreground">
              Warnings mark studies unlike the training data. The model still runs; review its output with more care.
            </p>
            <ul className="space-y-1 text-sm">
              {result.input_checks.map((item) => (
                <li key={item.check} className="flex gap-2">
                  <span className={item.status === "warning" ? "font-semibold text-amber-600" : "text-emerald-700"}>
                    {item.status === "warning" ? "Warning" : "OK"}
                  </span>
                  <span><span className="font-medium">{item.check.replace(/_/g, " ")}:</span> {item.detail}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
        {result && (
          <section className="space-y-3 rounded-xl border p-4">
            <h2 className="text-lg font-semibold">Predicted lesion measurements</h2>
            <p className="text-sm text-muted-foreground">Measurements span the full predicted region, including any disconnected foci. Checkpoint epoch {result.epoch}, {result.planes.join(", ")} {result.planes.length > 1 ? "planes fused" : "plane"}. {result.held_out_evaluation_available ? "Held-out research evaluation is available." : "Held-out evaluation is pending."}</p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b"><tr>
                  {["Region", "Volume (mL)", "Left–right (mm)", "Anterior–posterior (mm)", "Inferior–superior (mm)"].map((label) => <th key={label} scope="col" className="p-2">{label}</th>)}
                </tr></thead>
                <tbody>
                  {(Object.keys(regions) as (keyof typeof regions)[]).map((key) => {
                    const { volume_ml, extent_mm } = result.measurements[key];
                    return <tr key={key} className="border-b">
                      <th scope="row" className="p-2 font-medium">{regions[key]}</th>
                      {[volume_ml, extent_mm?.left_right, extent_mm?.anterior_posterior, extent_mm?.inferior_superior].map((value, index) => <td key={index} className="p-2 tabular-nums">{value ?? "—"}</td>)}
                    </tr>;
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </section>
    </Layout>
  );
}
