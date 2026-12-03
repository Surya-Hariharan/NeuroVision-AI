import { AlertTriangle, CheckCircle2, Download, Eye, EyeOff } from "lucide-react";
import { checkName, decodeFile, download, measurementsCsv, REGIONS, Result, TissueLabel, TISSUES } from "./lesion";

type Props = { result: Result; hidden: ReadonlySet<TissueLabel>; onToggle: (label: TissueLabel) => void };

const EXTENTS = [["left_right", "Left to right"], ["anterior_posterior", "Front to back"], ["inferior_superior", "Head to foot"]] as const;

export function Findings({ result, hidden, onToggle }: Props) {
  const { whole_tumor, tumor_core, enhancing_tumor } = result.measurements;
  const volumes: Record<TissueLabel, number> = {
    4: enhancing_tumor.volume_ml,
    1: Math.max(0, tumor_core.volume_ml - enhancing_tumor.volume_ml),
    2: Math.max(0, whole_tumor.volume_ml - tumor_core.volume_ml),
  };
  const warnings = result.input_checks.filter((item) => item.status === "warning");
  return (
    <div className="divide-y [&>*]:p-5">
      {warnings.length > 0 && (
        <section aria-labelledby="warnings-heading">
          <h2 id="warnings-heading" className="flex items-center gap-2 font-bold text-warning"><AlertTriangle aria-hidden className="size-4" /> Review with extra care</h2>
          <ul className="mt-2 space-y-2 text-[13px]">{warnings.map((item) => <li key={item.check}><strong className="font-medium">{checkName(item.check)}.</strong> <span className="text-muted-foreground">{item.detail}</span></li>)}</ul>
        </section>
      )}

      <section aria-labelledby="tumor-heading">
        <h2 id="tumor-heading" className="text-[13px] text-muted-foreground">Whole tumor volume</h2>
        <p className="mt-1 text-4xl font-bold tracking-tight">{whole_tumor.volume_ml.toFixed(1)} <span className="text-lg font-normal text-muted-foreground">mL</span></p>
        {whole_tumor.volume_ml === 0 ? <p className="mt-3 text-sm">The model found no tumor tissue. This does not rule out a tumor.</p> : (
          <div aria-hidden className="mt-3 flex h-2 gap-px overflow-hidden rounded-full bg-muted">
            {TISSUES.map(({ label, rgb }) => <div key={label} style={{ width: `${(100 * volumes[label]) / whole_tumor.volume_ml}%`, background: `rgb(${rgb})` }} />)}
          </div>
        )}
        <ul className="mt-3">
          {TISSUES.map(({ label, name, rgb }) => {
            const off = hidden.has(label);
            return (
              <li key={label}>
                <button type="button" aria-pressed={!off} onClick={() => onToggle(label)} title={off ? "Show on the scan" : "Hide on the scan"}
                  className="-mx-2 flex min-h-11 w-[calc(100%+1rem)] items-center gap-3 rounded-lg px-2 text-left text-sm hover:bg-muted">
                  <span aria-hidden className="size-3 shrink-0 rounded-sm border-2" style={{ background: off ? "transparent" : `rgb(${rgb})`, borderColor: `rgb(${rgb})` }} />
                  <span className={`flex-1 ${off ? "text-muted-foreground" : ""}`}>{name}</span>
                  <span className="whitespace-nowrap">{volumes[label].toFixed(1)} mL</span>
                  {off ? <EyeOff aria-hidden className="size-4 shrink-0 text-muted-foreground" /> : <Eye aria-hidden className="size-4 shrink-0 text-muted-foreground" />}
                </button>
              </li>
            );
          })}
        </ul>
      </section>

      <section aria-labelledby="regions-heading">
        <h2 id="regions-heading" className="font-bold">Regions</h2>
        {REGIONS.map(({ key, name, includes }) => {
          const { volume_ml, extent_mm } = result.measurements[key];
          return (
            <div key={key} className="mt-4">
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="text-sm font-medium">{name}</h3>
                <p className="text-sm font-medium">{volume_ml.toFixed(1)} mL</p>
              </div>
              <p className="text-[13px] text-muted-foreground">{includes}</p>
              {extent_mm && (
                <dl className="mt-1 text-[13px]">
                  {EXTENTS.map(([axis, term]) => (
                    <div key={axis} className="flex justify-between"><dt className="text-muted-foreground">{term}</dt><dd className="tabular-nums">{extent_mm[axis].toFixed(0)} mm</dd></div>
                  ))}
                </dl>
              )}
            </div>
          );
        })}
      </section>

      <details className="text-sm">
        <summary className="cursor-pointer font-bold">{result.input_checks.length - warnings.length} of {result.input_checks.length} input checks passed</summary>
        <ul className="mt-3 space-y-2 text-[13px]">
          {result.input_checks.filter((item) => item.status === "ok").map((item) => (
            <li key={item.check} className="flex gap-2"><CheckCircle2 aria-hidden className="mt-0.5 size-4 shrink-0 text-ready" /><span><strong className="font-medium">{checkName(item.check)}.</strong> <span className="text-muted-foreground">{item.detail}</span></span></li>
          ))}
        </ul>
      </details>

      <section aria-label="Export" className="flex flex-col gap-2">
        <button type="button" className="button-secondary" onClick={() => download(decodeFile(result.mask_nifti_gzip_base64, "segmentation.nii.gz"), "segmentation.nii.gz")}><Download aria-hidden className="size-4" /> Download mask</button>
        <button type="button" className="button-secondary" onClick={() => download(new Blob([measurementsCsv(result)], { type: "text/csv" }), "measurements.csv")}><Download aria-hidden className="size-4" /> Download measurements</button>
        <p className="mt-2 text-[13px] text-muted-foreground">
          Extent spans each whole predicted region and is not a clinical diameter. Model from epoch {result.epoch}.
          {result.held_out_evaluation_available ? "" : " Not yet evaluated on held-out patients."}
        </p>
      </section>
    </div>
  );
}
