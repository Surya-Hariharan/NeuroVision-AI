import { DragEvent, useCallback, useEffect, useState } from "react";
import LatticeLoader, { LatticeLoaderProps } from "@/components/lattice-loader/LatticeLoader";
import { Layout } from "@/components/layout";
import { Findings } from "@/features/Findings";
import { analyzeStudy, assignFiles, fetchSamples, fetchStatus, loadSample, ModelStatus, Result, Sample, Sequence, SEQUENCES, StudyFiles, TissueLabel } from "@/features/lesion";
import { Target, Upload } from "@/features/Upload";
import { HEATMAP_FLOOR, Overlay, View, VIEWS, VolumeViewer } from "@/features/VolumeViewer";

const MAX_BYTES = 40 * 1024 * 1024;

const BLOCKED: Record<ModelStatus, string> = {
  checking: "Checking the analysis server…",
  ready: "",
  "no-model": "No trained model yet. Finish notebook 2, then check the server again.",
  offline: "The analysis server is not running. You can still preview scans.",
};

function problemWith(file: File) {
  if (!/\.nii(\.gz)?$/i.test(file.name)) return `${file.name} was not added. Use a .nii or .nii.gz file.`;
  if (file.size > MAX_BYTES) return `${file.name} was not added. It is larger than 40 MB.`;
  return "";
}

function Segments<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; onChange: (value: T) => void;
  options: readonly { key: T; label: string; disabled?: boolean }[];
}) {
  return (
    <div role="group" aria-label={label} className="segments">
      {options.map((option) => (
        <button key={option.key} type="button" aria-pressed={value === option.key} disabled={option.disabled}
          onClick={() => onChange(option.key)} className="segment">{option.label}</button>
      ))}
    </div>
  );
}

type Phase = "idle" | "working" | "done" | "error";

export default function Review() {
  const [files, setFiles] = useState<StudyFiles>({});
  const [unmatched, setUnmatched] = useState<File[]>([]);
  const [problems, setProblems] = useState<string[]>([]);
  const [over, setOver] = useState<Target | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const [sequence, setSequence] = useState<Sequence>("flair");
  const [result, setResult] = useState<Result | null>(null);
  const [view, setView] = useState<View>("multi");
  const [overlay, setOverlay] = useState<Overlay>("none");
  const [opacity, setOpacity] = useState(0.5);
  const [hidden, setHidden] = useState<ReadonlySet<TissueLabel>>(new Set());
  const [status, setStatus] = useState<ModelStatus>("checking");
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [loadingSample, setLoadingSample] = useState("");
  const busy = phase === "working" || loadingSample !== "";

  const loaded = SEQUENCES.filter(({ key }) => files[key]).length;
  const reason = BLOCKED[status] || (loaded < 4 ? "Add all four sequences to analyze." : "");
  const shown = files[sequence] ? sequence : SEQUENCES.find(({ key }) => files[key])?.key;
  const scan = shown && files[shown];
  const viewing = Boolean(scan && (previewing || result));

  const refresh = useCallback(() => { setStatus("checking"); void fetchStatus().then(setStatus); }, []);
  useEffect(refresh, [refresh]);
  useEffect(() => {
    if (status !== "ready" && status !== "no-model") return;
    fetchSamples().then(setSamples).catch(() => setSamples([]));  // Samples are optional.
  }, [status]);
  // The finished loader stays long enough to be read, then leaves.
  useEffect(() => {
    if (phase !== "done") return;
    const timer = setTimeout(() => setPhase("idle"), 2200);
    return () => clearTimeout(timer);
  }, [phase]);
  // A file dropped outside the drop areas must not make the browser open it.
  useEffect(() => {
    const stop = (event: Event) => event.preventDefault();
    window.addEventListener("dragover", stop);
    window.addEventListener("drop", stop);
    return () => { window.removeEventListener("dragover", stop); window.removeEventListener("drop", stop); };
  }, []);

  /** Any change of files makes earlier findings stale. */
  function replaceFiles(next: StudyFiles) {
    setFiles(next);
    setResult(null);
    setOverlay("none");
    setError("");
    setPhase("idle");
  }

  function addFiles(added: File[], slot?: Sequence) {
    const accepted = added.filter((file) => !problemWith(file));
    setProblems(added.map(problemWith).filter(Boolean));
    if (!accepted.length) return;
    if (slot) return replaceFiles({ ...files, [slot]: accepted[0] });
    const { matched } = assignFiles(accepted);
    setUnmatched(accepted.filter((file) => !Object.values(matched).includes(file)));
    replaceFiles({ ...files, ...matched });
  }

  function remove(slot?: Sequence) {
    const next = { ...files };
    if (slot) delete next[slot];
    setProblems([]);
    if (!slot) setUnmatched([]);
    replaceFiles(slot ? next : {});
  }

  async function openSample(sample: Sample) {
    setLoadingSample(sample.id);
    setProblems([]);
    setUnmatched([]);
    try {
      replaceFiles(await loadSample(sample));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The sample could not be loaded.");
    } finally {
      setLoadingSample("");
    }
  }

  // "/review?sample=first", used by the home page, loads the first sample once.
  useEffect(() => {
    if (!samples.length || new URLSearchParams(window.location.search).get("sample") !== "first") return;
    window.history.replaceState(null, "", window.location.pathname);
    void openSample(samples[0]);
  }, [samples]);

  async function analyze() {
    setPhase("working");
    setError("");
    try {
      setResult(await analyzeStudy(files));
      setOverlay("mask");
      setHidden(new Set());
      setPhase("done");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Analysis failed.");
      setPhase("error");
      refresh();
    }
  }

  function leaveViewer() {
    if (!result) return setPreviewing(false);
    if (!window.confirm("Start a new study? The current results will be cleared.")) return;
    setPreviewing(false);
    remove();
  }

  function toggleTissue(label: TissueLabel) {
    const next = new Set(hidden);
    if (!next.delete(label)) next.add(label);
    setHidden(next);
    setOverlay("mask");
  }

  /** On the upload screen a drop goes to the slot under the pointer, otherwise files are sorted by name. */
  const target = (event: DragEvent) =>
    ((event.target as Element).closest?.("[data-slot]")?.getAttribute("data-slot") as Sequence | null) ?? "all";
  const drag = viewing || busy ? {} : {
    onDragOver: (event: DragEvent) => { if (event.dataTransfer.types.includes("Files")) { event.preventDefault(); setOver(target(event)); } },
    onDragLeave: (event: DragEvent) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(null); },
    onDrop: (event: DragEvent) => {
      event.preventDefault();
      const slot = target(event);
      setOver(null);
      addFiles(Array.from(event.dataTransfer.files), slot === "all" ? undefined : slot);
    },
  };

  const loader: LatticeLoaderProps | null = phase === "idle" ? null : {
    status: phase, label: "Reading three planes", doneLabel: "Analyzed in", errorLabel: "Failed after",
    pattern: "orbit", cellSize: 5, gap: 2, fontSize: 14, color: "hsl(var(--primary))",
  };

  return (
    <Layout status={status} onRefresh={refresh} fill={viewing}>
      <div {...drag} className="flex min-h-0 flex-1 flex-col">
        {!viewing || !scan || !shown ? (
          <Upload files={files} unmatched={unmatched.filter((file) => !Object.values(files).includes(file))} problems={problems}
            over={over} busy={busy} reason={reason} error={error} loader={loader} onFiles={addFiles} onRemove={remove}
            samples={samples} loadingSample={loadingSample} onSample={openSample} onAssign={(file, slot) => replaceFiles({ ...files, [slot]: file })} onAnalyze={analyze} onPreview={() => setPreviewing(true)} />
        ) : (
          <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[minmax(0,1fr)_340px] xl:grid-rows-[minmax(0,1fr)]">
            <h1 className="sr-only">MRI lesion review</h1>
            <section aria-label="Scan viewer" className="relative flex h-[65vh] min-h-[26rem] min-w-0 flex-col gap-3 p-3 sm:p-4 xl:h-auto xl:min-h-0">
              <div className="flex shrink-0 items-center gap-2 overflow-x-auto pb-1 xl:flex-wrap xl:overflow-visible">
                <Segments label="Sequence" value={shown} onChange={setSequence} options={SEQUENCES.map(({ key, label }) => ({ key, label, disabled: !files[key] }))} />
                <Segments label="Viewing plane" value={view} onChange={setView} options={VIEWS} />
                {result && (
                  <>
                    <Segments<Overlay> label="Overlay" value={overlay} onChange={setOverlay} options={[
                      { key: "none", label: "Scan only" }, { key: "mask", label: "Tumor" },
                      { key: "heatmap", label: "Grad-CAM++", disabled: !result.gradcam_nifti_gzip_base64 },
                    ]} />
                    <label className="flex shrink-0 items-center gap-2 px-1 text-[13px] text-muted-foreground">
                      Opacity
                      <input type="range" min="0.1" max="1" step="0.05" value={opacity} disabled={overlay === "none"}
                        onChange={(event) => setOpacity(Number(event.target.value))} className="w-24 accent-primary" />
                    </label>
                  </>
                )}
                <button type="button" onClick={leaveViewer} disabled={busy} className="button-secondary ml-auto !min-h-9 shrink-0">
                  {result ? "New study" : "Back to upload"}
                </button>
              </div>
              <VolumeViewer scan={scan} result={result} view={view} overlay={overlay} opacity={opacity} hidden={hidden} />
              {overlay === "heatmap" && (
                <p className="text-[13px] text-muted-foreground">
                  Grad-CAM++ shows what raised the tumor score on axial slice {(result?.gradcam_axial_index ?? 0) + 1} only. Values under {HEATMAP_FLOOR * 100}% of the peak are hidden. It is not a tumor outline.
                </p>
              )}
              {phase === "done" && loader && <div className="panel pointer-events-none absolute bottom-16 left-1/2 -translate-x-1/2 whitespace-nowrap px-4 py-3 shadow-lg"><LatticeLoader {...loader} /></div>}
            </section>
            <aside aria-label="Findings" className="border-t bg-card xl:min-h-0 xl:overflow-y-auto xl:border-l xl:border-t-0">
              {result ? <Findings result={result} hidden={hidden} onToggle={toggleTissue} /> : (
                <div className="flex flex-col gap-4 p-5">
                  <h2 className="text-lg font-bold">Not analyzed yet</h2>
                  <p className="text-sm text-muted-foreground">You are previewing the uploaded scans. Analysis adds tumor volumes, region extents and input checks.</p>
                  {loader && <LatticeLoader {...loader} />}
                  {error && <p role="alert" className="text-sm text-warning">{error}</p>}
                  <button type="button" onClick={analyze} disabled={busy || Boolean(reason)} className="button-primary">
                    {busy ? "Analyzing study" : error ? "Try again" : "Analyze study"}
                  </button>
                  <p role="status" className="text-[13px] text-muted-foreground">{busy ? "" : reason}</p>
                </div>
              )}
            </aside>
          </div>
        )}
      </div>
    </Layout>
  );
}
