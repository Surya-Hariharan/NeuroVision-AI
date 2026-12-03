import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Download, Trash2 } from "lucide-react";
import { Link } from "wouter";
import LatticeLoader from "@/components/lattice-loader/LatticeLoader";
import { Layout } from "@/components/layout";
import { checkName, deleteStudy, download, fetchStatus, fetchStudies, measurementsCsv, ModelStatus, REGIONS, Study } from "@/features/lesion";

const when = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export default function History() {
  const [status, setStatus] = useState<ModelStatus>("checking");
  const [studies, setStudies] = useState<Study[] | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    setStatus("checking");
    setError("");
    void fetchStatus().then(setStatus);
    fetchStudies().then(setStudies).catch((cause: Error) => setError(cause.message));
  }, []);
  useEffect(load, [load]);

  async function remove(study: Study) {
    if (!window.confirm(`Delete the analysis of ${study.label} from ${when(study.created)}?`)) return;
    try {
      await deleteStudy(study.id);
      setStudies((current) => current?.filter((item) => item.id !== study.id) ?? null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The analysis was not deleted.");
    }
  }

  return (
    <Layout status={status} onRefresh={load}>
      <div className="mx-auto flex w-full max-w-[960px] flex-col gap-6 px-4 py-8 sm:px-6 sm:py-12">
        <div>
          <h1 className="text-2xl font-bold tracking-tight sm:text-4xl">Analysis history</h1>
          <p className="mt-2 text-muted-foreground">Measurements saved on your analysis server. Scans and masks are not kept.</p>
        </div>
        {error && <p role="alert" className="text-sm text-warning">{error}</p>}
        {!studies && !error && <LatticeLoader label="Loading history" pattern="ripple" cellSize={5} gap={2} fontSize={14} color="hsl(var(--primary))" />}
        {studies?.length === 0 && (
          <div className="panel flex flex-col items-center gap-4 px-6 py-16 text-center">
            <p className="text-muted-foreground">No analyses yet. Each study you analyze appears here.</p>
            <Link href="/review" className="button-primary">Analyze a study</Link>
          </div>
        )}
        <ul className="flex flex-col gap-3">
          {studies?.map((study) => {
            const warnings = study.input_checks.filter((item) => item.status === "warning");
            return (
              <li key={study.id} className="panel panel-glide p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <h2 className="break-words font-bold">{study.label}</h2>
                    <p className="text-[13px] text-muted-foreground">{when(study.created)}. Model from epoch {study.epoch}.</p>
                  </div>
                  <div className="flex gap-2">
                    <button type="button" className="button-secondary !min-h-9" onClick={() => download(new Blob([measurementsCsv(study)], { type: "text/csv" }), `${study.label}-measurements.csv`)}><Download aria-hidden className="size-4" /> CSV</button>
                    <button type="button" aria-label={`Delete ${study.label}`} title="Delete" className="button-secondary !min-h-9 !px-3" onClick={() => remove(study)}><Trash2 aria-hidden className="size-4" /></button>
                  </div>
                </div>
                <dl className="mt-4 grid gap-4 sm:grid-cols-3">
                  {REGIONS.map(({ key, name }) => (
                    <div key={key}><dt className="text-[13px] text-muted-foreground">{name}</dt><dd className="text-2xl font-bold tracking-tight">{study.measurements[key].volume_ml.toFixed(1)} <span className="text-sm font-normal text-muted-foreground">mL</span></dd></div>
                  ))}
                </dl>
                {warnings.length > 0 && (
                  <details className="mt-4 text-[13px]">
                    <summary className="cursor-pointer text-warning"><AlertTriangle aria-hidden className="mr-2 inline size-4" />{warnings.length === 1 ? "1 input warning" : `${warnings.length} input warnings`}</summary>
                    <ul className="mt-2 space-y-1">{warnings.map((item) => <li key={item.check}><strong className="font-medium">{checkName(item.check)}.</strong> <span className="text-muted-foreground">{item.detail}</span></li>)}</ul>
                  </details>
                )}
              </li>
            );
          })}
        </ul>
      </div>
    </Layout>
  );
}
