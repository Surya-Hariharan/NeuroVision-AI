/** The first screen: collect the four sequences of one study. */
import { useRef } from "react";
import { Check, Upload as UploadIcon } from "lucide-react";
import LatticeLoader, { LatticeLoaderProps } from "@/components/lattice-loader/LatticeLoader";
import { Sample, Sequence, SEQUENCES, StudyFiles } from "./lesion";

export type Target = Sequence | "all";

type Props = {
  files: StudyFiles;
  unmatched: File[];
  problems: string[];
  over: Target | null;
  busy: boolean;
  reason: string;
  error: string;
  loader: LatticeLoaderProps | null;
  samples: Sample[];
  loadingSample: string;
  onSample: (sample: Sample) => void;
  onFiles: (files: File[], slot?: Sequence) => void;
  onRemove: (slot?: Sequence) => void;
  onAssign: (file: File, slot: Sequence) => void;
  onAnalyze: () => void;
  onPreview: () => void;
};

const size = (bytes: number) => (bytes < 1024 * 1024 ? `${Math.ceil(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`);

type PickerProps = { multiple?: boolean; disabled: boolean; onFiles: (files: File[]) => void; children: (open: () => void) => React.ReactNode };

/** A hidden file input behind whatever control the caller draws. */
function Picker({ multiple, disabled, onFiles, children }: PickerProps) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={input} type="file" accept=".nii,.gz" multiple={multiple} disabled={disabled} className="hidden"
        onChange={(event) => { onFiles(Array.from(event.currentTarget.files ?? [])); event.currentTarget.value = ""; }} />
      {children(() => input.current?.click())}
    </>
  );
}

export function Upload({ files, unmatched, problems, over, busy, reason, error, loader, samples, loadingSample, onSample, onFiles, onRemove, onAssign, onAnalyze, onPreview }: Props) {
  const loaded = SEQUENCES.filter(({ key }) => files[key]).length;
  const empty = SEQUENCES.filter(({ key }) => !files[key]);
  return (
    <div className="mx-auto flex w-full max-w-[880px] flex-col gap-4 px-4 py-8 sm:px-6 sm:py-12">
      <div>
        <h1 className="text-2xl font-bold tracking-tight sm:text-4xl">Add one patient’s MRI study</h1>
        <p className="mt-2 text-muted-foreground">Four co-registered, skull-stripped NIfTI volumes on a 1 mm grid.</p>
      </div>

      <Picker multiple disabled={busy} onFiles={onFiles}>
        {(open) => (
          <button type="button" onClick={open} disabled={busy}
            className={`mt-2 flex min-h-[220px] flex-col items-center justify-center gap-3 rounded-[10px] border border-dashed px-6 text-center transition-colors disabled:opacity-60 ${over === "all" ? "!border-primary bg-primary/10" : "!border-muted-foreground/40 bg-card enabled:hover:!border-primary"}`}>
            <UploadIcon aria-hidden className="size-6 text-primary" />
            <span className="text-lg font-medium">Drop all four files here, or <span className="text-primary underline underline-offset-4">choose files</span></span>
            <span className="text-[13px] text-muted-foreground">.nii or .nii.gz, under 40 MB each. Files named like case_flair.nii.gz are sorted for you.</span>
          </button>
        )}
      </Picker>

      <ul className="grid gap-4 sm:grid-cols-2">
        {SEQUENCES.map(({ key, label, hint }) => {
          const file = files[key];
          return (
            <li key={key} data-slot={key} className={`panel flex min-h-[120px] flex-col justify-between gap-3 p-4 transition-colors ${over === key ? "!border-primary !bg-primary/10" : ""}`}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 className="font-bold">{label}</h2>
                  <p className="text-[13px] text-muted-foreground">{hint}</p>
                </div>
                {file && <span className="grid size-5 shrink-0 place-items-center rounded-full bg-ready text-card"><Check aria-hidden className="size-3" /><span className="sr-only">Added</span></span>}
              </div>
              <Picker disabled={busy} onFiles={(picked) => onFiles(picked, key)}>
                {(open) => file ? (
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                    <p className="min-w-0 flex-1 truncate text-sm" title={file.name}>{file.name} <span className="text-[13px] text-muted-foreground">{size(file.size)}</span></p>
                    <button type="button" onClick={open} disabled={busy} aria-label={`Replace ${label}`} className="link min-h-8">Replace</button>
                    <button type="button" onClick={() => onRemove(key)} disabled={busy} aria-label={`Remove ${label}`} className="link min-h-8 !text-muted-foreground">Remove</button>
                  </div>
                ) : (
                  <button type="button" onClick={open} disabled={busy} className="link min-h-8 self-start">Drop or choose the {label} file</button>
                )}
              </Picker>
            </li>
          );
        })}
      </ul>

      {problems.length > 0 && (
        <ul role="alert" className="space-y-1 text-sm text-warning">{problems.map((problem) => <li key={problem} className="break-words">{problem}</li>)}</ul>
      )}
      {unmatched.map((file) => (
        <div key={file.name} className="panel flex flex-wrap items-center gap-2 p-3 text-sm">
          <p className="min-w-0 flex-1 break-words">Which sequence is {file.name}?</p>
          {empty.map(({ key, label }) => <button key={key} type="button" disabled={busy} onClick={() => onAssign(file, key)} className="button-secondary !min-h-9">{label}</button>)}
        </div>
      ))}
      {error && <p role="alert" className="rounded-[10px] border !border-warning/50 p-4 text-sm text-warning">{error}</p>}

      <div className="flex flex-wrap items-center gap-3 border-t pt-4">
        {loader ? <LatticeLoader {...loader} /> : <p className="text-sm text-muted-foreground">{loaded} of 4 added</p>}
        {loaded > 0 && <button type="button" onClick={() => onRemove()} disabled={busy} className="link min-h-8">Remove all</button>}
        <div className="ml-auto flex flex-wrap gap-2 max-sm:w-full">
          {loaded > 0 && <button type="button" onClick={onPreview} disabled={busy} className="button-secondary max-sm:flex-1">Preview scans</button>}
          <button type="button" onClick={onAnalyze} disabled={busy || Boolean(reason)} className="button-primary px-6 max-sm:flex-1">
            {loader?.status === "working" ? "Analyzing study" : error ? "Try again" : "Analyze study"}
          </button>
        </div>
        <p role="status" className="w-full text-right text-[13px] text-muted-foreground max-sm:text-left">{busy ? "" : reason}</p>
      </div>
      <p className="text-[13px] text-muted-foreground">Files stay in your browser until you analyze. The history keeps measurements and the study name, never images.</p>

      {samples.length > 0 && (
        <section aria-labelledby="samples-heading" className="mt-4 border-t pt-6">
          <h2 id="samples-heading" className="font-bold">No files at hand?</h2>
          <p className="text-[13px] text-muted-foreground">Load a BraTS study the model was not trained on.</p>
          <div className="mt-3 flex flex-wrap gap-2">
            {samples.map((sample) => (
              <button key={sample.id} type="button" disabled={busy} onClick={() => onSample(sample)} className="button-secondary">
                {loadingSample === sample.id ? "Loading sample" : sample.id}
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
